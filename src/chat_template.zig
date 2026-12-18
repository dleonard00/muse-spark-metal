//! Exact Zig implementation of Muse-Spark-Open-816B-A42B-NVFP4 `chat_template.jinja`
//! plus incremental assistant output parser (`OutputParser`) for streaming & batch generation.
//!
//! Critical Muse-Spark invariants:
//! - Generation stops ONLY on EOS tokens `[200001 (<|end_of_text|>), 200008 (<|eot|>)]`,
//!   NEVER on `<|eom|>` (200007), which separates internal reasoning / commentary / tool segments.
//! - Multimodal placeholders (`<|patch|>`, `<|video|>`, `<|audio|>`) are emitted strictly
//!   in-place from each message's content parts while collecting `MediaAttachment`s in order,
//!   preventing multi-turn duplication.

const std = @import("std");
const constants = @import("constants.zig");

const Allocator = std.mem.Allocator;

// Special token IDs from tokenizer_config.json / constants.zig
pub const BOS_TOKEN_ID: u32 = constants.BOS_TOKEN_ID; // 200000 <|begin_of_text|>
pub const EOS_TOKEN_ID_0: u32 = constants.EOS_TOKEN_ID_0; // 200001 <|end_of_text|>
pub const EOM_TOKEN_ID: u32 = constants.EOM_TOKEN_ID; // 200007 <|eom|> (DOES NOT STOP!)
pub const EOS_TOKEN_ID_1: u32 = constants.EOS_TOKEN_ID_1; // 200008 <|eot|>
pub const START_TOKEN_ID: u32 = 200022; // <|start|>
pub const MESSAGE_TOKEN_ID: u32 = 200023; // <|message|>

/// Returns true ONLY for terminal EOS tokens `[200001, 200008]`.
/// Explicitly returns false for `<|eom|>` (200007).
pub inline fn isStopToken(token_id: u32) bool {
    return token_id == EOS_TOKEN_ID_0 or token_id == EOS_TOKEN_ID_1;
}

pub const ReasoningEffort = enum {
    low,
    medium,
    high,
    xhigh,

    pub fn strength(self: ReasoningEffort) u16 {
        return switch (self) {
            .low => 8,
            .medium => 32,
            .high => 256,
            .xhigh => 512,
        };
    }

    pub fn strengthStr(self: ReasoningEffort) []const u8 {
        return switch (self) {
            .low => "8",
            .medium => "32",
            .high => "256",
            .xhigh => "512",
        };
    }

    pub fn toString(self: ReasoningEffort) []const u8 {
        return switch (self) {
            .low => "low",
            .medium => "medium",
            .high => "high",
            .xhigh => "xhigh",
        };
    }

    pub fn fromString(s: []const u8) error{UnsupportedReasoningEffort}!ReasoningEffort {
        if (std.mem.eql(u8, s, "low")) return .low;
        if (std.mem.eql(u8, s, "medium")) return .medium;
        if (std.mem.eql(u8, s, "high")) return .high;
        if (std.mem.eql(u8, s, "xhigh")) return .xhigh;
        return error.UnsupportedReasoningEffort;
    }
};

pub const DeferredRenderMode = enum {
    tool_name_and_description,
    tool_name_only,

    pub fn fromString(s: []const u8) DeferredRenderMode {
        if (std.mem.eql(u8, s, "tool_name_only")) return .tool_name_only;
        return .tool_name_and_description;
    }
};

pub const MediaKind = enum {
    image,
    video,
    audio,
};

pub const MediaAttachment = struct {
    kind: MediaKind,
    /// URL, file path, or `data:<mime>;base64,...` URI (owned by RenderedPrompt).
    url: []u8,
    /// Optional format hint (e.g. "wav", "mp3" from `input_audio.format`).
    format: ?[]u8 = null,
    /// Optional detail hint (e.g. "high", "low", "auto" from `image_url.detail`).
    detail: ?[]u8 = null,

    pub fn deinit(self: *MediaAttachment, allocator: Allocator) void {
        allocator.free(self.url);
        if (self.format) |f| allocator.free(f);
        if (self.detail) |d| allocator.free(d);
    }
};

pub const RenderOptions = struct {
    add_generation_prompt: bool = true,
    reasoning_effort: ReasoningEffort = .xhigh,
    cutoff_date: []const u8 = "2026-01-04",
    current_date: ?[]const u8 = null,
    deferred_render_mode: DeferredRenderMode = .tool_name_and_description,
    tools: ?std.json.Value = null,
    response_format: ?std.json.Value = null,
};

pub const RenderedPrompt = struct {
    prompt: []u8,
    attachments: []MediaAttachment,

    pub fn deinit(self: *RenderedPrompt, allocator: Allocator) void {
        allocator.free(self.prompt);
        for (self.attachments) |*a| a.deinit(allocator);
        allocator.free(self.attachments);
    }
};

pub const RenderError = error{
    InvalidMessage,
    InvalidToolCallArguments,
    MissingToolName,
    OutOfMemory,
};

// ============================================================================
// Current date helper (C time/gmtime_r, no @cImport)
// ============================================================================

const CTm = extern struct {
    tm_sec: c_int,
    tm_min: c_int,
    tm_hour: c_int,
    tm_mday: c_int,
    tm_mon: c_int,
    tm_year: c_int,
    tm_wday: c_int,
    tm_yday: c_int,
    tm_isdst: c_int,
    tm_gmtoff: c_long,
    tm_zone: ?[*:0]const u8,
};

extern "c" fn time(tloc: ?*i64) i64;
extern "c" fn localtime_r(timer: *const i64, result: *CTm) ?*CTm;

/// Formats the current local date as `YYYY-MM-DD` (matching Jinja `strftime_now('%Y-%m-%d')`).
pub fn formatCurrentDateLocal(buf: *[10]u8) []const u8 {
    var now = time(null);
    var tm: CTm = undefined;
    if (localtime_r(&now, &tm) == null) {
        return "2026-01-04";
    }
    const year: u32 = @intCast(tm.tm_year + 1900);
    const mon: u32 = @intCast(tm.tm_mon + 1);
    const day: u32 = @intCast(tm.tm_mday);
    return std.fmt.bufPrint(buf, "{d:0>4}-{d:0>2}-{d:0>2}", .{ year, mon, day }) catch "2026-01-04";
}

// ============================================================================
// Escaping helpers (exact match to chat_template.jinja macros)
// ============================================================================

/// Neutralize control sequences: `<|` -> `< |`, `<image>` -> `< image>`,
/// `<video>` -> `< video>`, `<audio>` -> `< audio>`.
pub fn appendEsc(allocator: Allocator, out: *std.ArrayList(u8), s: []const u8) Allocator.Error!void {
    var i: usize = 0;
    while (i < s.len) {
        if (s[i] == '<') {
            if (i + 1 < s.len and s[i + 1] == '|') {
                try out.appendSlice(allocator, "< |");
                i += 2;
                continue;
            }
            if (std.mem.startsWith(u8, s[i..], "<image>")) {
                try out.appendSlice(allocator, "< image>");
                i += 7;
                continue;
            }
            if (std.mem.startsWith(u8, s[i..], "<video>")) {
                try out.appendSlice(allocator, "< video>");
                i += 7;
                continue;
            }
            if (std.mem.startsWith(u8, s[i..], "<audio>")) {
                try out.appendSlice(allocator, "< audio>");
                i += 7;
                continue;
            }
        }
        try out.append(allocator, s[i]);
        i += 1;
    }
}

/// `esc(value) | replace('\r', ' ') | replace('\n', ' ')`
pub fn appendEscHeader(allocator: Allocator, out: *std.ArrayList(u8), s: []const u8) Allocator.Error!void {
    var tmp: std.ArrayList(u8) = .empty;
    defer tmp.deinit(allocator);
    try appendEsc(allocator, &tmp, s);
    for (tmp.items) |ch| {
        if (ch == '\r' or ch == '\n') {
            try out.append(allocator, ' ');
        } else {
            try out.append(allocator, ch);
        }
    }
}

/// `esc_header(value)` + XML attribute escaping (`&`, `"`, `'`, `<`, `>`).
pub fn appendEscAttr(allocator: Allocator, out: *std.ArrayList(u8), s: []const u8) Allocator.Error!void {
    var tmp: std.ArrayList(u8) = .empty;
    defer tmp.deinit(allocator);
    try appendEscHeader(allocator, &tmp, s);
    for (tmp.items) |ch| {
        switch (ch) {
            '&' => try out.appendSlice(allocator, "&amp;"),
            '"' => try out.appendSlice(allocator, "&quot;"),
            '\'' => try out.appendSlice(allocator, "&#39;"),
            '<' => try out.appendSlice(allocator, "&lt;"),
            '>' => try out.appendSlice(allocator, "&gt;"),
            else => try out.append(allocator, ch),
        }
    }
}

fn appendReasoningStrengthReplacements(allocator: Allocator, out: *std.ArrayList(u8), s: []const u8) Allocator.Error!void {
    var i: usize = 0;
    while (i < s.len) {
        if (std.mem.startsWith(u8, s[i..], "Reasoning effort")) {
            try out.appendSlice(allocator, "Reasoning strength");
            i += "Reasoning effort".len;
        } else if (std.mem.startsWith(u8, s[i..], "Reasoning Effort")) {
            try out.appendSlice(allocator, "Reasoning Strength");
            i += "Reasoning Effort".len;
        } else if (std.mem.startsWith(u8, s[i..], "reasoning effort")) {
            try out.appendSlice(allocator, "reasoning strength");
            i += "reasoning effort".len;
        } else if (std.mem.startsWith(u8, s[i..], "REASONING EFFORT")) {
            try out.appendSlice(allocator, "REASONING STRENGTH");
            i += "REASONING EFFORT".len;
        } else {
            try out.append(allocator, s[i]);
            i += 1;
        }
    }
}

fn containsAsciiCaseInsensitive(haystack: []const u8, needle_lower: []const u8) bool {
    if (needle_lower.len == 0) return true;
    if (haystack.len < needle_lower.len) return false;
    const limit = haystack.len - needle_lower.len + 1;
    var i: usize = 0;
    while (i < limit) : (i += 1) {
        var ok = true;
        for (needle_lower, 0..) |nc, j| {
            if (std.ascii.toLower(haystack[i + j]) != nc) {
                ok = false;
                break;
            }
        }
        if (ok) return true;
    }
    return false;
}

// ============================================================================
// Python-compatible `tojson` (`json.dumps(..., ensure_ascii=False)`)
// ============================================================================

pub fn writeJsonString(allocator: Allocator, out: *std.ArrayList(u8), s: []const u8) Allocator.Error!void {
    try out.append(allocator, '"');
    for (s) |b| {
        switch (b) {
            '"' => try out.appendSlice(allocator, "\\\""),
            '\\' => try out.appendSlice(allocator, "\\\\"),
            '\x08' => try out.appendSlice(allocator, "\\b"),
            '\x0c' => try out.appendSlice(allocator, "\\f"),
            '\n' => try out.appendSlice(allocator, "\\n"),
            '\r' => try out.appendSlice(allocator, "\\r"),
            '\t' => try out.appendSlice(allocator, "\\t"),
            else => {
                if (b < 0x20) {
                    const hex = "0123456789abcdef";
                    try out.appendSlice(allocator, &[_]u8{ '\\', 'u', '0', '0', hex[b >> 4], hex[b & 0x0f] });
                } else {
                    try out.append(allocator, b);
                }
            },
        }
    }
    try out.append(allocator, '"');
}

fn writeFloat(allocator: Allocator, out: *std.ArrayList(u8), f: f64) Allocator.Error!void {
    var buf: [64]u8 = undefined;
    const s = std.fmt.bufPrint(&buf, "{d}", .{f}) catch return;
    try out.appendSlice(allocator, s);
    // Match Python float formatting: include ".0" if it looks like an integer without decimal/exponent
    if (std.mem.indexOfAny(u8, s, ".eE") == null) {
        try out.appendSlice(allocator, ".0");
    }
}

/// Serializes `std.json.Value` matching Python Jinja2 `| tojson` (`ensure_ascii=False`,
/// separators `", "` and `": "`, insertion key order preserved).
pub fn writePythonJson(allocator: Allocator, out: *std.ArrayList(u8), val: std.json.Value) Allocator.Error!void {
    switch (val) {
        .null => try out.appendSlice(allocator, "null"),
        .bool => |b| try out.appendSlice(allocator, if (b) "true" else "false"),
        .integer => |n| {
            var buf: [32]u8 = undefined;
            const s = std.fmt.bufPrint(&buf, "{d}", .{n}) catch unreachable;
            try out.appendSlice(allocator, s);
        },
        .float => |f| try writeFloat(allocator, out, f),
        .number_string => |ns| try out.appendSlice(allocator, ns),
        .string => |s| try writeJsonString(allocator, out, s),
        .array => |arr| {
            try out.append(allocator, '[');
            for (arr.items, 0..) |item, idx| {
                if (idx > 0) try out.appendSlice(allocator, ", ");
                try writePythonJson(allocator, out, item);
            }
            try out.append(allocator, ']');
        },
        .object => |obj| {
            try out.append(allocator, '{');
            var it = obj.iterator();
            var idx: usize = 0;
            while (it.next()) |entry| : (idx += 1) {
                if (idx > 0) try out.appendSlice(allocator, ", ");
                try writeJsonString(allocator, out, entry.key_ptr.*);
                try out.appendSlice(allocator, ": ");
                try writePythonJson(allocator, out, entry.value_ptr.*);
            }
            try out.append(allocator, '}');
        },
    }
}

// ============================================================================
// JSON field helpers
// ============================================================================

fn getStringField(obj: std.json.ObjectMap, key: []const u8) ?[]const u8 {
    const v = obj.get(key) orelse return null;
    return switch (v) {
        .string => |s| s,
        else => null,
    };
}

fn isTruthy(val: ?std.json.Value) bool {
    const v = val orelse return false;
    return switch (v) {
        .null => false,
        .bool => |b| b,
        .integer => |n| n != 0,
        .float => |f| f != 0.0,
        .number_string => |s| s.len > 0 and !std.mem.eql(u8, s, "0"),
        .string => |s| s.len > 0,
        .array => |a| a.items.len > 0,
        .object => |o| o.count() > 0,
    };
}

fn isExplicitFalse(val: ?std.json.Value) bool {
    const v = val orelse return false;
    return switch (v) {
        .bool => |b| !b,
        else => false,
    };
}

// ============================================================================
// Multimodal content rendering + attachment extraction
// ============================================================================

fn extractMediaAttachment(
    allocator: Allocator,
    kind: MediaKind,
    part: std.json.ObjectMap,
    attachments: *std.ArrayList(MediaAttachment),
) Allocator.Error!void {
    var url: ?[]const u8 = null;
    var format: ?[]const u8 = null;
    var detail: ?[]const u8 = null;
    var built_data_uri: ?[]u8 = null;
    defer if (built_data_uri) |b| allocator.free(b);

    switch (kind) {
        .image => {
            if (part.get("image_url")) |iu| {
                switch (iu) {
                    .string => |s| url = s,
                    .object => |o| {
                        url = getStringField(o, "url");
                        detail = getStringField(o, "detail");
                    },
                    else => {},
                }
            }
            if (url == null) url = getStringField(part, "url");
            if (url == null) url = getStringField(part, "image");
            if (url == null) url = getStringField(part, "image_base64");
            if (detail == null) detail = getStringField(part, "detail");
        },
        .video => {
            if (part.get("video_url")) |vu| {
                switch (vu) {
                    .string => |s| url = s,
                    .object => |o| url = getStringField(o, "url"),
                    else => {},
                }
            }
            if (url == null) url = getStringField(part, "url");
            if (url == null) url = getStringField(part, "video");
        },
        .audio => {
            if (part.get("input_audio")) |ia| {
                switch (ia) {
                    .string => |s| url = s,
                    .object => |o| {
                        const data = getStringField(o, "data");
                        format = getStringField(o, "format");
                        if (data) |d| {
                            if (std.mem.startsWith(u8, d, "data:")) {
                                url = d;
                            } else {
                                const fmt_str = format orelse "wav";
                                built_data_uri = try std.fmt.allocPrint(allocator, "data:audio/{s};base64,{s}", .{ fmt_str, d });
                                url = built_data_uri;
                            }
                        }
                    },
                    else => {},
                }
            }
            if (url == null) {
                if (getStringField(part, "data")) |d| {
                    if (format == null) format = getStringField(part, "format");
                    if (std.mem.startsWith(u8, d, "data:")) {
                        url = d;
                    } else {
                        const fmt_str = format orelse "wav";
                        built_data_uri = try std.fmt.allocPrint(allocator, "data:audio/{s};base64,{s}", .{ fmt_str, d });
                        url = built_data_uri;
                    }
                }
            }
            if (url == null) {
                if (part.get("audio_url")) |au| {
                    switch (au) {
                        .string => |s| url = s,
                        .object => |o| url = getStringField(o, "url"),
                        else => {},
                    }
                }
            }
            if (url == null) url = getStringField(part, "url");
            if (url == null) url = getStringField(part, "audio");
            if (format == null) format = getStringField(part, "format");
        },
    }

    const owned_url = try allocator.dupe(u8, url orelse "");
    errdefer allocator.free(owned_url);
    const owned_fmt = if (format) |f| try allocator.dupe(u8, f) else null;
    errdefer if (owned_fmt) |f| allocator.free(f);
    const owned_detail = if (detail) |d| try allocator.dupe(u8, d) else null;

    try attachments.append(allocator, .{
        .kind = kind,
        .url = owned_url,
        .format = owned_fmt,
        .detail = owned_detail,
    });
}

fn renderContent(
    allocator: Allocator,
    out: *std.ArrayList(u8),
    content_opt: ?std.json.Value,
    attachments: ?*std.ArrayList(MediaAttachment),
) Allocator.Error!void {
    const content = content_opt orelse return;
    switch (content) {
        .null => return,
        .string => |s| try appendEsc(allocator, out, s),
        .array => |arr| {
            for (arr.items) |part_val| {
                if (part_val != .object) continue;
                const part = part_val.object;
                const part_type = getStringField(part, "type") orelse "";
                if (std.mem.eql(u8, part_type, "image") or
                    std.mem.eql(u8, part_type, "input_image") or
                    std.mem.eql(u8, part_type, "image_url"))
                {
                    try out.appendSlice(allocator, "<|patch|>");
                    if (attachments) |att| try extractMediaAttachment(allocator, .image, part, att);
                } else if (std.mem.eql(u8, part_type, "video") or
                    std.mem.eql(u8, part_type, "input_video") or
                    std.mem.eql(u8, part_type, "video_url"))
                {
                    try out.appendSlice(allocator, "<|video|>");
                    if (attachments) |att| try extractMediaAttachment(allocator, .video, part, att);
                } else if (std.mem.eql(u8, part_type, "audio") or
                    std.mem.eql(u8, part_type, "input_audio") or
                    std.mem.eql(u8, part_type, "audio_url"))
                {
                    try out.appendSlice(allocator, "<|audio|>");
                    if (attachments) |att| try extractMediaAttachment(allocator, .audio, part, att);
                } else if (std.mem.eql(u8, part_type, "text") or
                    std.mem.eql(u8, part_type, "input_text") or
                    std.mem.eql(u8, part_type, "output_text"))
                {
                    if (getStringField(part, "text")) |t| {
                        try appendEsc(allocator, out, t);
                    }
                }
            }
        },
        else => {},
    }
}

// ============================================================================
// Tool definitions & ATEM tool call rendering
// ============================================================================

fn appendFnLine(
    allocator: Allocator,
    out: *std.ArrayList(u8),
    name: []const u8,
    fn_obj: std.json.ObjectMap,
    deferred: bool,
    mode: DeferredRenderMode,
) Allocator.Error!void {
    const desc = getStringField(fn_obj, "description") orelse "";
    var name_json: std.ArrayList(u8) = .empty;
    defer name_json.deinit(allocator);
    try writeJsonString(allocator, &name_json, name);

    if (deferred) {
        var full_desc: std.ArrayList(u8) = .empty;
        defer full_desc.deinit(allocator);
        if (mode != .tool_name_only) {
            try full_desc.appendSlice(allocator, desc);
            try full_desc.append(allocator, ' ');
        }
        try full_desc.appendSlice(allocator, "[deferred: use tool_search to load full schema]");

        var desc_json: std.ArrayList(u8) = .empty;
        defer desc_json.deinit(allocator);
        try writeJsonString(allocator, &desc_json, full_desc.items);

        try out.appendSlice(allocator, "\n{\"name\": ");
        try appendEsc(allocator, out, name_json.items);
        try out.appendSlice(allocator, ", \"description\": ");
        try appendEsc(allocator, out, desc_json.items);
        try out.appendSlice(allocator, ", \"defer_loading\": true}");
    } else {
        var desc_json: std.ArrayList(u8) = .empty;
        defer desc_json.deinit(allocator);
        try writeJsonString(allocator, &desc_json, desc);

        var p_json: std.ArrayList(u8) = .empty;
        defer p_json.deinit(allocator);

        const p_val = fn_obj.get("parameters");
        if (p_val == null or p_val.? == .null) {
            try p_json.appendSlice(allocator, "{\"type\": \"object\", \"properties\": {}, \"additionalProperties\": false}");
        } else if (p_val.? == .object) {
            const p_obj = p_val.?.object;
            if (p_obj.count() == 0) {
                try p_json.appendSlice(allocator, "{\"type\": \"object\", \"properties\": {}, \"additionalProperties\": false}");
            } else if (!p_obj.contains("additionalProperties")) {
                try writePythonJson(allocator, &p_json, p_val.?);
                if (p_json.items.len > 0 and p_json.items[p_json.items.len - 1] == '}') {
                    p_json.items.len -= 1;
                    try p_json.appendSlice(allocator, ", \"additionalProperties\": false}");
                }
            } else {
                try writePythonJson(allocator, &p_json, p_val.?);
            }
        } else {
            try writePythonJson(allocator, &p_json, p_val.?);
        }

        try out.appendSlice(allocator, "\n{\"name\": ");
        try appendEsc(allocator, out, name_json.items);
        try out.appendSlice(allocator, ", \"description\": ");
        try appendEsc(allocator, out, desc_json.items);
        try out.appendSlice(allocator, ", \"parameters\": ");
        try appendEsc(allocator, out, p_json.items);
        try out.append(allocator, '}');
    }
}

fn renderToolDefs(
    allocator: Allocator,
    out: *std.ArrayList(u8),
    tools: []const std.json.Value,
    mode: DeferredRenderMode,
) Allocator.Error!void {
    try out.appendSlice(allocator,
        \\In this environment you have access to a set of tools you can use to answer the user's question.
        \\
        \\You can invoke a function by writing a "<atem:function_calls>" block like the following as part of your reply to the user:
        \\<atem:function_calls>
        \\<atem:invoke name="$FUNCTION_NAME">
        \\<atem:parameter name="$PARAMETER_NAME">$PARAMETER_VALUE</atem:parameter>
        \\...
        \\</atem:invoke>
        \\</atem:function_calls>
        \\
        \\String and scalar parameters should be specified as is, while lists and objects should use JSON format. Note that spaces for string values are not stripped. The output is not expected to be valid XML and is parsed with regular expressions.
        \\Here are the functions available in JSONSchema format:
        \\
    );

    var meta: std.ArrayList(u8) = .empty;
    defer meta.deinit(allocator);
    var fns: std.ArrayList(u8) = .empty;
    defer fns.deinit(allocator);
    var loose = false;

    for (tools) |tool_val| {
        if (tool_val != .object) continue;
        const tool = tool_val.object;
        const ttype = getStringField(tool, "type");
        if (ttype != null and std.mem.eql(u8, ttype.?, "namespace")) {
            const ns_deferred = isTruthy(tool.get("defer_loading"));
            const raw_ns_desc = getStringField(tool, "description") orelse "";
            const ns_name = getStringField(tool, "name") orelse "";
            const members: []const std.json.Value = if (tool.get("tools")) |tv|
                (if (tv == .array) tv.array.items else &.{})
            else
                &.{};

            var flag_t = false;
            var flag_f = false;
            for (members) |m_val| {
                if (m_val != .object) continue;
                const mfn = if (m_val.object.get("function")) |fv|
                    (if (fv == .object) fv.object else m_val.object)
                else
                    m_val.object;
                const d = mfn.get("defer_loading");
                if (!isExplicitFalse(d)) flag_t = true;
                if (isExplicitFalse(d)) flag_f = true;
            }

            var ns_desc_buf: std.ArrayList(u8) = .empty;
            defer ns_desc_buf.deinit(allocator);
            if (ns_deferred) {
                if (mode == .tool_name_only) {
                    try ns_desc_buf.appendSlice(allocator, "[deferred: use tool_search to load descriptions and schemas]");
                } else {
                    if (raw_ns_desc.len > 0) {
                        try ns_desc_buf.appendSlice(allocator, raw_ns_desc);
                        try ns_desc_buf.append(allocator, ' ');
                    }
                    try ns_desc_buf.appendSlice(allocator, "[deferred: use tool_search to discover functions]");
                }
            } else {
                try ns_desc_buf.appendSlice(allocator, raw_ns_desc);
            }

            var ns_name_json: std.ArrayList(u8) = .empty;
            defer ns_name_json.deinit(allocator);
            try writeJsonString(allocator, &ns_name_json, ns_name);
            var ns_desc_json: std.ArrayList(u8) = .empty;
            defer ns_desc_json.deinit(allocator);
            try writeJsonString(allocator, &ns_desc_json, ns_desc_buf.items);

            try meta.appendSlice(allocator, "\n{\"name\": ");
            try appendEsc(allocator, &meta, ns_name_json.items);
            try meta.appendSlice(allocator, ", \"description\": ");
            try appendEsc(allocator, &meta, ns_desc_json.items);
            if (ns_deferred) {
                try meta.appendSlice(allocator, ", \"has_deferred_functions\": true}");
            } else {
                try meta.append(allocator, '}');
            }

            for (members) |m_val| {
                if (m_val != .object) continue;
                const mfn = if (m_val.object.get("function")) |fv|
                    (if (fv == .object) fv.object else m_val.object)
                else
                    m_val.object;
                const mfn_name = getStringField(mfn, "name") orelse "";
                const eager = flag_t and flag_f and isExplicitFalse(mfn.get("defer_loading"));
                if (!ns_deferred or eager or mode == .tool_name_only) {
                    const full_name = try std.fmt.allocPrint(allocator, "{s}.{s}", .{ ns_name, mfn_name });
                    defer allocator.free(full_name);
                    const fn_deferred = if (ns_deferred) !eager else isTruthy(mfn.get("defer_loading"));
                    try appendFnLine(allocator, &fns, full_name, mfn, fn_deferred, mode);
                }
            }
        } else {
            const fn_obj = if (tool.get("function")) |fv|
                (if (fv == .object) fv.object else tool)
            else
                tool;
            const fn_name = getStringField(fn_obj, "name") orelse "";
            if (!loose) {
                try meta.appendSlice(allocator, "\n{\"name\": \"\", \"description\": \"\"}");
                loose = true;
            }
            const fn_deferred = isTruthy(fn_obj.get("defer_loading"));
            try appendFnLine(allocator, &fns, fn_name, fn_obj, fn_deferred, mode);
        }
    }

    try out.appendSlice(allocator, "// Tool metadata");
    try out.appendSlice(allocator, meta.items);
    try out.appendSlice(allocator, "\n// Function schemas");
    try out.appendSlice(allocator, fns.items);
    try out.appendSlice(allocator,
        \\
        \\
        \\Here are examples of how to call functions in the tool set. To make parallel tool calls, emit each call as its own message (one tool call per message) in consecutive messages, as shown below:
        \\(If the tool namespace is not specified, invoke the function directly as `example_function_name_1` rather than `example_tool_name_1.example_function_name_1`)
        \\
        \\to=example_tool_name_1.example_function_name_1
        \\
        \\<atem:function_calls>
        \\<atem:invoke name="example_tool_name_1.example_function_name_1">
        \\<atem:parameter name="example_parameter_1">value_1</atem:parameter>
        \\</atem:invoke>
        \\</atem:function_calls>
        \\
        \\to=example_tool_name_2.example_function_name_2
        \\
        \\<atem:function_calls>
        \\<atem:invoke name="example_tool_name_2.example_function_name_2">
        \\<atem:parameter name="example_parameter_2">This is the value for the second parameter
        \\that can span
        \\"multiple" lines
        \\</atem:parameter>
        \\<atem:parameter name="example_parameter_3">value_3</atem:parameter>
        \\</atem:invoke>
        \\</atem:function_calls>
    );
}

fn renderValidRecipients(
    allocator: Allocator,
    out: *std.ArrayList(u8),
    tools_slice: ?[]const std.json.Value,
) Allocator.Error!void {
    try out.appendSlice(allocator,
        \\Use the appropriate recipient for each message:
        \\
        \\- "self": private reasoning and tool planning.
        \\- "commentary": user-visible intermediate updates while the assistant will continue working, including messages sent to the user before or between tool calls.
        \\
    );

    var recipients: std.ArrayList([]u8) = .empty;
    defer {
        for (recipients.items) |r| allocator.free(r);
        recipients.deinit(allocator);
    }
    try recipients.append(allocator, try allocator.dupe(u8, "\"self\""));
    try recipients.append(allocator, try allocator.dupe(u8, "\"commentary\""));

    if (tools_slice) |tools| {
        if (tools.len > 0) {
            var first_fn: ?[]const u8 = null;
            var ns_list: std.ArrayList([]u8) = .empty;
            defer {
                for (ns_list.items) |n| allocator.free(n);
                ns_list.deinit(allocator);
            }

            for (tools) |tool_val| {
                if (tool_val != .object) continue;
                const tool = tool_val.object;
                const ttype = getStringField(tool, "type");
                if (ttype != null and std.mem.eql(u8, ttype.?, "namespace")) {
                    const ns_name = getStringField(tool, "name") orelse "";
                    var item: std.ArrayList(u8) = .empty;
                    errdefer item.deinit(allocator);
                    try item.append(allocator, '"');
                    try appendEscHeader(allocator, &item, ns_name);
                    try item.appendSlice(allocator, ".*\"");
                    try ns_list.append(allocator, try item.toOwnedSlice(allocator));
                } else if (first_fn == null) {
                    const fn_obj = if (tool.get("function")) |fv|
                        (if (fv == .object) fv.object else tool)
                    else
                        tool;
                    first_fn = getStringField(fn_obj, "name") orelse "";
                }
            }

            if (first_fn) |ff| {
                var item: std.ArrayList(u8) = .empty;
                errdefer item.deinit(allocator);
                try item.appendSlice(allocator, "\"[func_name] (e.g., ");
                try appendEscHeader(allocator, &item, ff);
                try item.appendSlice(allocator, ")\"");
                try recipients.append(allocator, try item.toOwnedSlice(allocator));
            }
            for (ns_list.items) |n| {
                try recipients.append(allocator, try allocator.dupe(u8, n));
            }
            try out.appendSlice(allocator, "- \"tool\" or \"[tool name]\": the name of the tool to call.\n");
        }
    }

    try recipients.append(allocator, try allocator.dupe(u8, "\"user\""));
    try out.appendSlice(allocator, "- \"user\": messages that end the assistant turn, such as a completed response or clarification question that waits for the user's reply; do not use for pre-tool updates or partial responses.\n\n# Valid recipients: ");
    for (recipients.items, 0..) |r, idx| {
        if (idx > 0) try out.appendSlice(allocator, ", ");
        try out.appendSlice(allocator, r);
    }
    try out.append(allocator, '.');
}

fn renderAtemToolCall(
    allocator: Allocator,
    out: *std.ArrayList(u8),
    tc: std.json.ObjectMap,
) RenderError!void {
    const fn_val = tc.get("function") orelse return error.InvalidToolCallArguments;
    if (fn_val != .object) return error.InvalidToolCallArguments;
    const fn_obj = fn_val.object;
    const fn_name = getStringField(fn_obj, "name") orelse "";

    var parsed_args: ?std.json.Parsed(std.json.Value) = null;
    defer if (parsed_args) |p| p.deinit();

    const empty_map = std.json.ObjectMap.empty;
    const args_map: std.json.ObjectMap = blk: {
        const raw_args = fn_obj.get("arguments") orelse break :blk empty_map;
        switch (raw_args) {
            .object => |o| break :blk o,
            .string => |s| {
                const trimmed = std.mem.trim(u8, s, " \t\r\n");
                if (trimmed.len == 0) break :blk empty_map;
                parsed_args = std.json.parseFromSlice(std.json.Value, allocator, trimmed, .{}) catch
                    return error.InvalidToolCallArguments;
                if (parsed_args.?.value != .object) return error.InvalidToolCallArguments;
                break :blk parsed_args.?.value.object;
            },
            .null => break :blk empty_map,
            else => return error.InvalidToolCallArguments,
        }
    };

    try out.appendSlice(allocator, "<atem:function_calls>\n<atem:invoke name=\"");
    try appendEscAttr(allocator, out, fn_name);
    try out.appendSlice(allocator, "\">\n");

    var it = args_map.iterator();
    while (it.next()) |entry| {
        try out.appendSlice(allocator, "<atem:parameter name=\"");
        try appendEscAttr(allocator, out, entry.key_ptr.*);
        try out.appendSlice(allocator, "\">");

        const v = entry.value_ptr.*;
        switch (v) {
            .bool => |b| try out.appendSlice(allocator, if (b) "true" else "false"),
            .null => try out.appendSlice(allocator, "null"),
            .object, .array => {
                var jbuf: std.ArrayList(u8) = .empty;
                defer jbuf.deinit(allocator);
                try writePythonJson(allocator, &jbuf, v);
                try appendEsc(allocator, out, jbuf.items);
            },
            .string => |s| try appendEsc(allocator, out, s),
            .integer => |n| {
                var nbuf: [32]u8 = undefined;
                const ns = std.fmt.bufPrint(&nbuf, "{d}", .{n}) catch unreachable;
                try appendEsc(allocator, out, ns);
            },
            .float => |f| {
                var fbuf: std.ArrayList(u8) = .empty;
                defer fbuf.deinit(allocator);
                try writeFloat(allocator, &fbuf, f);
                try appendEsc(allocator, out, fbuf.items);
            },
            .number_string => |ns| try appendEsc(allocator, out, ns),
        }

        try out.appendSlice(allocator, "</atem:parameter>\n");
    }

    try out.appendSlice(allocator, "</atem:invoke>\n</atem:function_calls>");
}

// ============================================================================
// Main Chat Template Renderer
// ============================================================================

/// Renders OpenAI-format messages into the exact Muse-Spark prompt string while
/// extracting all multimodal attachments in exact positional order.
pub fn render(
    allocator: Allocator,
    messages: []const std.json.Value,
    opts: RenderOptions,
) RenderError!RenderedPrompt {
    var out: std.ArrayList(u8) = .empty;
    errdefer out.deinit(allocator);

    var attachments: std.ArrayList(MediaAttachment) = .empty;
    errdefer {
        for (attachments.items) |*a| a.deinit(allocator);
        attachments.deinit(allocator);
    }

    const tools_slice: ?[]const std.json.Value = if (opts.tools) |tv|
        (if (tv == .array and tv.array.items.len > 0) tv.array.items else null)
    else
        null;

    // <|begin_of_text|>
    try out.appendSlice(allocator, "<|begin_of_text|>");

    // Extract leading system/developer message if present
    var instructions: ?[]u8 = null;
    defer if (instructions) |ins| allocator.free(ins);

    var rest: []const std.json.Value = messages;
    if (messages.len > 0 and messages[0] == .object) {
        const first_role = getStringField(messages[0].object, "role") orelse "";
        if (std.mem.eql(u8, first_role, "system") or std.mem.eql(u8, first_role, "developer")) {
            var raw_sys: std.ArrayList(u8) = .empty;
            defer raw_sys.deinit(allocator);
            try renderContent(allocator, &raw_sys, messages[0].object.get("content"), &attachments);
            var replaced: std.ArrayList(u8) = .empty;
            errdefer replaced.deinit(allocator);
            try appendReasoningStrengthReplacements(allocator, &replaced, raw_sys.items);
            instructions = try replaced.toOwnedSlice(allocator);
            rest = messages[1..];
        }
    }

    // Assemble system parts
    var sys_parts: std.ArrayList([]u8) = .empty;
    defer {
        for (sys_parts.items) |p| allocator.free(p);
        sys_parts.deinit(allocator);
    }

    try sys_parts.append(allocator, try allocator.dupe(u8, "You are a helpful AI assistant."));
    try sys_parts.append(allocator, try std.fmt.allocPrint(allocator, "Knowledge cutoff: {s}.", .{opts.cutoff_date}));

    if (opts.current_date) |cd| {
        if (cd.len > 0) {
            try sys_parts.append(allocator, try std.fmt.allocPrint(allocator, "Current date: {s}.", .{cd}));
        }
    }

    if (instructions) |ins| {
        if (ins.len > 0) {
            try sys_parts.append(allocator, try allocator.dupe(u8, ins));
        }
    }

    if (tools_slice) |ts| {
        var td_buf: std.ArrayList(u8) = .empty;
        defer td_buf.deinit(allocator);
        try renderToolDefs(allocator, &td_buf, ts, opts.deferred_render_mode);
        const trimmed = std.mem.trim(u8, td_buf.items, " \t\r\n");
        try sys_parts.append(allocator, try allocator.dupe(u8, trimmed));
    }

    if (opts.response_format) |rf| {
        if (rf == .object) {
            const rf_type = getStringField(rf.object, "type") orelse "";
            if (std.mem.eql(u8, rf_type, "json_schema")) {
                const schema_opt: ?std.json.Value = blk: {
                    if (rf.object.get("json_schema")) |js_val| {
                        if (js_val == .object) {
                            if (js_val.object.get("schema")) |sv| break :blk sv;
                        }
                    }
                    break :blk rf.object.get("schema");
                };
                if (schema_opt) |schema_val| {
                    var rf_buf: std.ArrayList(u8) = .empty;
                    errdefer rf_buf.deinit(allocator);
                    try rf_buf.appendSlice(
                        allocator,
                        "In your final response to the user's latest message the output must adhere to the following json schema: ",
                    );
                    try writePythonJson(allocator, &rf_buf, schema_val);
                    try sys_parts.append(allocator, try rf_buf.toOwnedSlice(allocator));
                }
            }
        }
    }

    const ins_slice = instructions orelse "";
    if (!containsAsciiCaseInsensitive(ins_slice, "reasoning strength:")) {
        try sys_parts.append(allocator, try std.fmt.allocPrint(
            allocator,
            "Reasoning strength: {s}.",
            .{opts.reasoning_effort.strengthStr()},
        ));
    }

    {
        var rec_buf: std.ArrayList(u8) = .empty;
        defer rec_buf.deinit(allocator);
        try renderValidRecipients(allocator, &rec_buf, tools_slice);
        const trimmed = std.mem.trim(u8, rec_buf.items, " \t\r\n");
        try sys_parts.append(allocator, try allocator.dupe(u8, trimmed));
    }

    // Emit system turn
    try out.appendSlice(allocator, "<|start|>system<|message|>");
    for (sys_parts.items, 0..) |part, idx| {
        if (idx > 0) try out.appendSlice(allocator, "\n\n");
        try out.appendSlice(allocator, part);
    }
    try out.appendSlice(allocator, "<|eot|>");

    // Emit remaining messages
    for (rest, 0..) |msg_val, idx| {
        if (msg_val != .object) return error.InvalidMessage;
        const msg = msg_val.object;
        const role = getStringField(msg, "role") orelse return error.InvalidMessage;

        const next_same_role: bool = if (idx + 1 < rest.len and rest[idx + 1] == .object) blk: {
            const next_role = getStringField(rest[idx + 1].object, "role") orelse "";
            break :blk std.mem.eql(u8, next_role, role);
        } else false;
        const end_token = if (next_same_role) "<|eom|>" else "<|eot|>";

        if (std.mem.eql(u8, role, "system") or std.mem.eql(u8, role, "developer")) {
            try out.appendSlice(allocator, "<|start|>");
            try out.appendSlice(allocator, role);
            try out.appendSlice(allocator, "<|message|>");
            try renderContent(allocator, &out, msg.get("content"), &attachments);
            try out.appendSlice(allocator, "<|eot|>");
        } else if (std.mem.eql(u8, role, "user")) {
            try out.appendSlice(allocator, "<|start|>user<|message|>");
            if (isTruthy(msg.get("render_timestamp"))) {
                if (getStringField(msg, "timestamp")) |ts| {
                    if (ts.len > 0) {
                        try out.append(allocator, '[');
                        try appendEscHeader(allocator, &out, ts);
                        try out.appendSlice(allocator, "] ");
                    }
                }
            }
            try renderContent(allocator, &out, msg.get("content"), &attachments);
            try out.appendSlice(allocator, "<|eot|>");
        } else if (std.mem.eql(u8, role, "tool")) {
            var tname = getStringField(msg, "name");
            if (tname == null or tname.?.len == 0) {
                const tcid = getStringField(msg, "tool_call_id");
                var resolved: ?[]const u8 = tcid;
                if (tcid) |target_id| {
                    for (messages) |m_val| {
                        if (m_val != .object) continue;
                        if (m_val.object.get("tool_calls")) |tcs_val| {
                            if (tcs_val != .array) continue;
                            for (tcs_val.array.items) |tc_val| {
                                if (tc_val != .object) continue;
                                const tc_id = getStringField(tc_val.object, "id") orelse continue;
                                if (std.mem.eql(u8, tc_id, target_id)) {
                                    if (tc_val.object.get("function")) |fv| {
                                        if (fv == .object) {
                                            if (getStringField(fv.object, "name")) |fn_n| {
                                                resolved = fn_n;
                                            }
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
                tname = resolved;
            }
            if (tname == null or tname.?.len == 0) return error.MissingToolName;

            try out.appendSlice(allocator, "<|start|>tool ");
            try appendEscHeader(allocator, &out, tname.?);
            try out.appendSlice(allocator, "<|message|><tool_output name=\"");
            try appendEscAttr(allocator, &out, tname.?);
            try out.appendSlice(allocator, "\">\n");
            try renderContent(allocator, &out, msg.get("content"), &attachments);
            try out.appendSlice(allocator, "\n</tool_output><|eot|>");
        } else if (std.mem.eql(u8, role, "assistant")) {
            try out.appendSlice(allocator, "<|start|>assistant");
            var turn_start: []const u8 = "";

            const reasoning: ?[]const u8 = blk: {
                if (getStringField(msg, "reasoning_content")) |rc| {
                    if (rc.len > 0) break :blk rc;
                }
                if (getStringField(msg, "reasoning")) |r| {
                    if (r.len > 0) break :blk r;
                }
                break :blk null;
            };

            if (reasoning) |r| {
                try out.appendSlice(allocator, turn_start);
                try out.appendSlice(allocator, " to=self<|message|>");
                try appendEsc(allocator, &out, r);
                try out.appendSlice(allocator, "<|eom|>");
                turn_start = "<|start|>assistant";
            }

            var body_buf: std.ArrayList(u8) = .empty;
            defer body_buf.deinit(allocator);
            try renderContent(allocator, &body_buf, msg.get("content"), &attachments);

            const tool_calls_slice: ?[]const std.json.Value = if (msg.get("tool_calls")) |tcv|
                (if (tcv == .array and tcv.array.items.len > 0) tcv.array.items else null)
            else
                null;

            if (tool_calls_slice) |tcs| {
                if (body_buf.items.len > 0) {
                    try out.appendSlice(allocator, turn_start);
                    try out.appendSlice(allocator, " to=commentary<|message|>");
                    try out.appendSlice(allocator, body_buf.items);
                    try out.appendSlice(allocator, "<|eom|>");
                    turn_start = "<|start|>assistant";
                }
                for (tcs, 0..) |tc_val, tc_idx| {
                    if (tc_val != .object) return error.InvalidToolCallArguments;
                    const fn_val = tc_val.object.get("function") orelse return error.InvalidToolCallArguments;
                    if (fn_val != .object) return error.InvalidToolCallArguments;
                    const tc_name = getStringField(fn_val.object, "name") orelse "";

                    try out.appendSlice(allocator, turn_start);
                    try out.appendSlice(allocator, " to=");
                    try appendEscHeader(allocator, &out, tc_name);
                    try out.appendSlice(allocator, "<|message|>");
                    turn_start = "<|start|>assistant";

                    try renderAtemToolCall(allocator, &out, tc_val.object);
                    try out.appendSlice(allocator, if (tc_idx + 1 == tcs.len) end_token else "<|eom|>");
                }
            } else if (body_buf.items.len > 0 or reasoning == null) {
                const recipient = blk: {
                    if (getStringField(msg, "recipient")) |rec| {
                        if (rec.len > 0) break :blk rec;
                    }
                    break :blk "user";
                };
                const end_turn: bool = if (std.mem.eql(u8, recipient, "user"))
                    true
                else if (std.mem.eql(u8, recipient, "self") or std.mem.eql(u8, recipient, "commentary"))
                    false
                else if (msg.get("end_turn")) |et|
                    isTruthy(et)
                else
                    false;

                try out.appendSlice(allocator, turn_start);
                try out.appendSlice(allocator, " to=");
                try appendEscHeader(allocator, &out, recipient);
                try out.appendSlice(allocator, "<|message|>");
                try out.appendSlice(allocator, body_buf.items);
                try out.appendSlice(allocator, if (end_turn) "<|eot|>" else "<|eom|>");
            }
        }
    }

    if (opts.add_generation_prompt) {
        try out.appendSlice(allocator, "<|start|>assistant");
    }

    return .{
        .prompt = try out.toOwnedSlice(allocator),
        .attachments = try attachments.toOwnedSlice(allocator),
    };
}

/// Convenience helper: renders from a JSON string representing the OpenAI `messages` array.
pub fn renderFromJson(
    allocator: Allocator,
    messages_json: []const u8,
    opts: RenderOptions,
) !RenderedPrompt {
    const parsed = try std.json.parseFromSlice(std.json.Value, allocator, messages_json, .{});
    defer parsed.deinit();
    if (parsed.value != .array) return error.InvalidMessage;
    return render(allocator, parsed.value.array.items, opts);
}

// ============================================================================
// Incremental Assistant Output Parser (`OutputParser`)
// ============================================================================

pub const ParsedToolCall = struct {
    id: []u8,
    name: []u8,
    arguments_json: []u8,

    pub fn deinit(self: *ParsedToolCall, allocator: Allocator) void {
        allocator.free(self.id);
        allocator.free(self.name);
        allocator.free(self.arguments_json);
    }
};

pub const OutputEvent = union(enum) {
    reasoning_delta: []u8,
    content_delta: []u8,
    commentary_delta: []u8,
    tool_call: ParsedToolCall,

    pub fn deinit(self: *OutputEvent, allocator: Allocator) void {
        switch (self.*) {
            .reasoning_delta => |s| allocator.free(s),
            .content_delta => |s| allocator.free(s),
            .commentary_delta => |s| allocator.free(s),
            .tool_call => |*tc| tc.deinit(allocator),
        }
    }
};

pub fn freeEvents(allocator: Allocator, events: *std.ArrayList(OutputEvent)) void {
    for (events.items) |*ev| ev.deinit(allocator);
    events.clearRetainingCapacity();
}

/// Incrementally parses Muse-Spark assistant output segments:
/// - `to=self<|message|>...<|eom|>` -> `reasoning_delta`
/// - `to=commentary<|message|>...<|eom|>` -> `commentary_delta`
/// - `to=<tool><|message|><atem:function_calls>...<|eom|>/<|eot|>` -> `tool_call`
/// - `to=user<|message|>...<|eot|>` -> `content_delta`
///
/// Buffers incomplete multi-byte UTF-8 sequences across ByteLevel BPE tokens so
/// every emitted text delta is valid UTF-8.
pub const OutputParser = struct {
    const State = enum {
        header,
        body_reasoning,
        body_content,
        body_commentary,
        body_tool,
    };

    allocator: Allocator,
    tools: ?std.json.Value,
    state: State = .header,
    header_buf: std.ArrayList(u8) = .empty,
    tool_buf: std.ArrayList(u8) = .empty,
    recipient: std.ArrayList(u8) = .empty,
    utf8_pending: [4]u8 = undefined,
    utf8_len: usize = 0,
    tool_call_counter: u32 = 0,
    stopped: bool = false,

    pub fn init(allocator: Allocator, tools: ?std.json.Value) OutputParser {
        return .{
            .allocator = allocator,
            .tools = tools,
        };
    }

    pub fn deinit(self: *OutputParser) void {
        self.header_buf.deinit(self.allocator);
        self.tool_buf.deinit(self.allocator);
        self.recipient.deinit(self.allocator);
    }

    pub fn isInReasoning(self: *const OutputParser) bool {
        return self.state == .body_reasoning;
    }

    /// Feeds one generated token `(token_id, decoded_bytes)`.
    /// Returns `false` ONLY when EOS (`200001` or `200008`) is received (stop generation).
    /// Returns `true` on `<|eom|>` (`200007`) and all non-EOS tokens (continue generation).
    pub fn feedToken(
        self: *OutputParser,
        token_id: u32,
        token_bytes: []const u8,
        events: *std.ArrayList(OutputEvent),
    ) Allocator.Error!bool {
        if (self.stopped) return false;

        if (isStopToken(token_id)) {
            try self.flushSegment(events, true);
            self.stopped = true;
            return false;
        }

        if (token_id == EOM_TOKEN_ID) {
            try self.flushSegment(events, false);
            self.state = .header;
            self.header_buf.clearRetainingCapacity();
            self.tool_buf.clearRetainingCapacity();
            self.recipient.clearRetainingCapacity();
            return true; // NEVER stop on <|eom|>!
        }

        if (token_id == START_TOKEN_ID) {
            if (self.state != .header) {
                try self.flushSegment(events, false);
                self.state = .header;
                self.header_buf.clearRetainingCapacity();
                self.tool_buf.clearRetainingCapacity();
                self.recipient.clearRetainingCapacity();
            }
            return true;
        }

        if (token_id == MESSAGE_TOKEN_ID) {
            try self.enterBodyFromHeader();
            return true;
        }

        // Ignore BOS or other control tokens in header
        if (token_id == BOS_TOKEN_ID) return true;

        try self.feedRawBodyOrHeader(token_bytes, events);
        return true;
    }

    /// Feeds raw text that may contain literal special token markers (`<|start|>`,
    /// `<|message|>`, `<|eom|>`, `<|eot|>`, `<|end_of_text|>`). Useful for testing or
    /// parsing pre-decoded assistant output.
    pub fn feedText(
        self: *OutputParser,
        text: []const u8,
        events: *std.ArrayList(OutputEvent),
    ) Allocator.Error!void {
        var pos: usize = 0;
        while (pos < text.len and !self.stopped) {
            const next_tag = std.mem.indexOf(u8, text[pos..], "<|");
            if (next_tag == null) {
                try self.feedRawBodyOrHeader(text[pos..], events);
                break;
            }
            const tag_pos = pos + next_tag.?;
            if (tag_pos > pos) {
                try self.feedRawBodyOrHeader(text[pos..tag_pos], events);
            }
            const rem = text[tag_pos..];
            if (std.mem.startsWith(u8, rem, "<|eot|>")) {
                _ = try self.feedToken(EOS_TOKEN_ID_1, "<|eot|>", events);
                pos = tag_pos + "<|eot|>".len;
            } else if (std.mem.startsWith(u8, rem, "<|end_of_text|>")) {
                _ = try self.feedToken(EOS_TOKEN_ID_0, "<|end_of_text|>", events);
                pos = tag_pos + "<|end_of_text|>".len;
            } else if (std.mem.startsWith(u8, rem, "<|eom|>")) {
                _ = try self.feedToken(EOM_TOKEN_ID, "<|eom|>", events);
                pos = tag_pos + "<|eom|>".len;
            } else if (std.mem.startsWith(u8, rem, "<|start|>")) {
                _ = try self.feedToken(START_TOKEN_ID, "<|start|>", events);
                pos = tag_pos + "<|start|>".len;
            } else if (std.mem.startsWith(u8, rem, "<|message|>")) {
                _ = try self.feedToken(MESSAGE_TOKEN_ID, "<|message|>", events);
                pos = tag_pos + "<|message|>".len;
            } else {
                // Literal "<|" not a known turn control token
                try self.feedRawBodyOrHeader("<|", events);
                pos = tag_pos + 2;
            }
        }
    }

    /// Flushes any pending state at end-of-generation (e.g. `max_tokens` reached).
    pub fn finish(self: *OutputParser, events: *std.ArrayList(OutputEvent)) Allocator.Error!void {
        if (!self.stopped) {
            try self.flushSegment(events, true);
            self.stopped = true;
        }
    }

    fn enterBodyFromHeader(self: *OutputParser) Allocator.Error!void {
        const hdr = std.mem.trim(u8, self.header_buf.items, " \t\r\n");
        const rec: []const u8 = if (std.mem.indexOf(u8, hdr, "to=")) |idx|
            std.mem.trim(u8, hdr[idx + 3 ..], " \t\r\n")
        else
            hdr;

        self.recipient.clearRetainingCapacity();
        try self.recipient.appendSlice(self.allocator, rec);
        self.header_buf.clearRetainingCapacity();
        self.tool_buf.clearRetainingCapacity();
        self.utf8_len = 0;

        const r = self.recipient.items;
        if (std.mem.eql(u8, r, "self")) {
            self.state = .body_reasoning;
        } else if (std.mem.eql(u8, r, "user") or r.len == 0) {
            self.state = .body_content;
        } else if (std.mem.eql(u8, r, "commentary")) {
            self.state = .body_commentary;
        } else {
            self.state = .body_tool;
        }
    }

    fn feedRawBodyOrHeader(
        self: *OutputParser,
        bytes: []const u8,
        events: *std.ArrayList(OutputEvent),
    ) Allocator.Error!void {
        if (bytes.len == 0) return;
        switch (self.state) {
            .header => {
                try self.header_buf.appendSlice(self.allocator, bytes);
            },
            .body_tool => {
                try self.tool_buf.appendSlice(self.allocator, bytes);
            },
            .body_reasoning, .body_content, .body_commentary => {
                try self.emitUtf8Streaming(bytes, events);
            },
        }
    }

    fn emitUtf8Streaming(
        self: *OutputParser,
        bytes: []const u8,
        events: *std.ArrayList(OutputEvent),
    ) Allocator.Error!void {
        var combined: std.ArrayList(u8) = .empty;
        defer combined.deinit(self.allocator);
        try combined.ensureTotalCapacity(self.allocator, self.utf8_len + bytes.len);
        if (self.utf8_len > 0) {
            try combined.appendSlice(self.allocator, self.utf8_pending[0..self.utf8_len]);
            self.utf8_len = 0;
        }
        try combined.appendSlice(self.allocator, bytes);

        const data = combined.items;
        var out: std.ArrayList(u8) = .empty;
        errdefer out.deinit(self.allocator);

        var i: usize = 0;
        while (i < data.len) {
            const b0 = data[i];
            const seq_len: usize = if (b0 < 0x80)
                1
            else if (b0 >= 0xC2 and b0 <= 0xDF)
                2
            else if (b0 >= 0xE0 and b0 <= 0xEF)
                3
            else if (b0 >= 0xF0 and b0 <= 0xF4)
                4
            else {
                // Invalid leading byte -> U+FFFD
                try out.appendSlice(self.allocator, "\xEF\xBF\xBD");
                i += 1;
                continue;
            };

            if (i + seq_len > data.len) {
                // Incomplete trailing UTF-8 sequence: hold until next token
                const rem = data.len - i;
                @memcpy(self.utf8_pending[0..rem], data[i..]);
                self.utf8_len = rem;
                break;
            }

            if (seq_len == 1) {
                try out.append(self.allocator, b0);
                i += 1;
            } else if (std.unicode.utf8Decode(data[i .. i + seq_len])) |_| {
                try out.appendSlice(self.allocator, data[i .. i + seq_len]);
                i += seq_len;
            } else |_| {
                try out.appendSlice(self.allocator, "\xEF\xBF\xBD");
                i += 1;
            }
        }

        if (out.items.len > 0) {
            const slice = try out.toOwnedSlice(self.allocator);
            switch (self.state) {
                .body_reasoning => try events.append(self.allocator, .{ .reasoning_delta = slice }),
                .body_content => try events.append(self.allocator, .{ .content_delta = slice }),
                .body_commentary => try events.append(self.allocator, .{ .commentary_delta = slice }),
                else => self.allocator.free(slice),
            }
        } else {
            out.deinit(self.allocator);
        }
    }

    fn flushSegment(self: *OutputParser, events: *std.ArrayList(OutputEvent), is_final: bool) Allocator.Error!void {
        // Flush incomplete UTF-8 bytes as replacement char if any
        if (self.utf8_len > 0) {
            self.utf8_len = 0;
            const repl = try self.allocator.dupe(u8, "\xEF\xBF\xBD");
            switch (self.state) {
                .body_reasoning => try events.append(self.allocator, .{ .reasoning_delta = repl }),
                .body_content => try events.append(self.allocator, .{ .content_delta = repl }),
                .body_commentary => try events.append(self.allocator, .{ .commentary_delta = repl }),
                else => self.allocator.free(repl),
            }
        }

        switch (self.state) {
            .body_tool => {
                if (self.tool_buf.items.len > 0) {
                    const parsed_any = try self.parseAtemBlock(self.tool_buf.items, events);
                    if (!parsed_any) {
                        // Fallback: if recipient wasn't valid ATEM, surface body as content
                        const s = try self.allocator.dupe(u8, self.tool_buf.items);
                        try events.append(self.allocator, .{ .content_delta = s });
                    }
                    self.tool_buf.clearRetainingCapacity();
                }
            },
            .header => {
                // If model stopped while still in header without ever emitting <|message|>,
                // and text wasn't an incomplete "to=..." header, surface it as fallback content.
                if (is_final and self.header_buf.items.len > 0) {
                    const trimmed = std.mem.trim(u8, self.header_buf.items, " \t\r\n");
                    if (trimmed.len > 0 and !std.mem.startsWith(u8, trimmed, "to=") and !std.mem.startsWith(u8, trimmed, "assistant")) {
                        const s = try self.allocator.dupe(u8, self.header_buf.items);
                        try events.append(self.allocator, .{ .content_delta = s });
                    }
                    self.header_buf.clearRetainingCapacity();
                }
            },
            else => {},
        }
    }

    fn lookupParamSchemaType(self: *const OutputParser, func_name: []const u8, param_name: []const u8) ?[]const u8 {
        const tv = self.tools orelse return null;
        if (tv != .array) return null;
        for (tv.array.items) |tool_val| {
            if (tool_val != .object) continue;
            const tool = tool_val.object;
            const ttype = getStringField(tool, "type");
            if (ttype != null and std.mem.eql(u8, ttype.?, "namespace")) {
                const ns_name = getStringField(tool, "name") orelse continue;
                if (!std.mem.startsWith(u8, func_name, ns_name)) continue;
                if (func_name.len <= ns_name.len or func_name[ns_name.len] != '.') continue;
                const short_name = func_name[ns_name.len + 1 ..];
                const members = if (tool.get("tools")) |mv| (if (mv == .array) mv.array.items else continue) else continue;
                for (members) |m_val| {
                    if (m_val != .object) continue;
                    const mfn = if (m_val.object.get("function")) |fv|
                        (if (fv == .object) fv.object else m_val.object)
                    else
                        m_val.object;
                    const mname = getStringField(mfn, "name") orelse continue;
                    if (std.mem.eql(u8, mname, short_name)) {
                        return extractPropType(mfn, param_name);
                    }
                }
            } else {
                const fn_obj = if (tool.get("function")) |fv|
                    (if (fv == .object) fv.object else tool)
                else
                    tool;
                const fname = getStringField(fn_obj, "name") orelse continue;
                if (std.mem.eql(u8, fname, func_name)) {
                    return extractPropType(fn_obj, param_name);
                }
            }
        }
        return null;
    }

    fn extractPropType(fn_obj: std.json.ObjectMap, param_name: []const u8) ?[]const u8 {
        const params = fn_obj.get("parameters") orelse return null;
        if (params != .object) return null;
        const props = params.object.get("properties") orelse return null;
        if (props != .object) return null;
        const pdef = props.object.get(param_name) orelse return null;
        if (pdef != .object) return null;
        return getStringField(pdef.object, "type");
    }

    fn parseAtemBlock(
        self: *OutputParser,
        body: []const u8,
        events: *std.ArrayList(OutputEvent),
    ) Allocator.Error!bool {
        var found_any = false;
        var pos: usize = 0;

        while (pos < body.len) {
            const inv_rel = std.mem.indexOf(u8, body[pos..], "<atem:invoke") orelse break;
            const inv_start = pos + inv_rel;
            const gt_rel = std.mem.indexOfScalar(u8, body[inv_start..], '>') orelse break;
            const open_tag = body[inv_start .. inv_start + gt_rel + 1];
            const inner_start = inv_start + gt_rel + 1;

            const close_rel = std.mem.indexOf(u8, body[inner_start..], "</atem:invoke>");
            const inner_end = if (close_rel) |r| inner_start + r else body.len;
            const inner = body[inner_start..inner_end];

            const raw_name = extractXmlAttr(open_tag, "name") orelse self.recipient.items;
            const func_name = try unescapeXmlAttr(self.allocator, raw_name);
            errdefer self.allocator.free(func_name);

            // Build JSON arguments object
            var args_json: std.ArrayList(u8) = .empty;
            errdefer args_json.deinit(self.allocator);
            try args_json.append(self.allocator, '{');

            var p_pos: usize = 0;
            var p_count: usize = 0;
            while (p_pos < inner.len) {
                const p_rel = std.mem.indexOf(u8, inner[p_pos..], "<atem:parameter") orelse break;
                const p_start = p_pos + p_rel;
                const p_gt = std.mem.indexOfScalar(u8, inner[p_start..], '>') orelse break;
                const p_open = inner[p_start .. p_start + p_gt + 1];
                const val_start = p_start + p_gt + 1;
                const p_close_rel = std.mem.indexOf(u8, inner[val_start..], "</atem:parameter>") orelse break;
                const val_end = val_start + p_close_rel;
                const raw_val = inner[val_start..val_end];

                const raw_pname = extractXmlAttr(p_open, "name") orelse "";
                const pname = try unescapeXmlAttr(self.allocator, raw_pname);
                defer self.allocator.free(pname);

                if (p_count > 0) try args_json.appendSlice(self.allocator, ", ");
                try writeJsonString(self.allocator, &args_json, pname);
                try args_json.appendSlice(self.allocator, ": ");
                try self.writeAtemParamJsonValue(&args_json, func_name, pname, raw_val);
                p_count += 1;

                p_pos = val_end + "</atem:parameter>".len;
            }
            try args_json.append(self.allocator, '}');

            const call_id = try std.fmt.allocPrint(self.allocator, "call_{d}", .{self.tool_call_counter});
            errdefer self.allocator.free(call_id);
            self.tool_call_counter += 1;

            try events.append(self.allocator, .{
                .tool_call = .{
                    .id = call_id,
                    .name = func_name,
                    .arguments_json = try args_json.toOwnedSlice(self.allocator),
                },
            });
            found_any = true;
            pos = if (close_rel != null) inner_end + "</atem:invoke>".len else body.len;
        }

        return found_any;
    }

    fn writeAtemParamJsonValue(
        self: *const OutputParser,
        out: *std.ArrayList(u8),
        func_name: []const u8,
        param_name: []const u8,
        raw_val: []const u8,
    ) Allocator.Error!void {
        const schema_type = self.lookupParamSchemaType(func_name, param_name);

        if (schema_type) |st| {
            if (std.mem.eql(u8, st, "string")) {
                try writeJsonString(self.allocator, out, raw_val);
                return;
            }
            if (std.mem.eql(u8, st, "boolean") or
                std.mem.eql(u8, st, "integer") or
                std.mem.eql(u8, st, "number") or
                std.mem.eql(u8, st, "object") or
                std.mem.eql(u8, st, "array"))
            {
                const trimmed = std.mem.trim(u8, raw_val, " \t\r\n");
                if (trimmed.len > 0 and isValidJson(self.allocator, trimmed)) {
                    try out.appendSlice(self.allocator, trimmed);
                    return;
                }
                try writeJsonString(self.allocator, out, raw_val);
                return;
            }
        }

        // Heuristic when no schema type is specified:
        // Note: "spaces for string values are not stripped" — only parse as non-string JSON
        // when there are no leading/trailing spaces (except around JSON objects/arrays).
        if (std.mem.eql(u8, raw_val, "true") or std.mem.eql(u8, raw_val, "false") or std.mem.eql(u8, raw_val, "null")) {
            try out.appendSlice(self.allocator, raw_val);
            return;
        }
        const trimmed = std.mem.trim(u8, raw_val, " \t\r\n");
        if (trimmed.len >= 2 and ((trimmed[0] == '{' and trimmed[trimmed.len - 1] == '}') or
            (trimmed[0] == '[' and trimmed[trimmed.len - 1] == ']')))
        {
            if (isValidJson(self.allocator, trimmed)) {
                try out.appendSlice(self.allocator, trimmed);
                return;
            }
        }
        if (raw_val.len > 0 and raw_val.len == trimmed.len and isJsonNumberLiteral(raw_val)) {
            try out.appendSlice(self.allocator, raw_val);
            return;
        }
        try writeJsonString(self.allocator, out, raw_val);
    }
};

fn isValidJson(allocator: Allocator, s: []const u8) bool {
    return std.json.Scanner.validate(allocator, s) catch false;
}

fn isJsonNumberLiteral(s: []const u8) bool {
    if (s.len == 0) return false;
    var i: usize = 0;
    if (s[i] == '-') {
        i += 1;
        if (i == s.len) return false;
    }
    if (s[i] == '0') {
        i += 1;
        if (i < s.len and std.ascii.isDigit(s[i])) return false; // leading zero
    } else if (s[i] >= '1' and s[i] <= '9') {
        while (i < s.len and std.ascii.isDigit(s[i])) : (i += 1) {}
    } else {
        return false;
    }
    if (i < s.len and s[i] == '.') {
        i += 1;
        if (i == s.len or !std.ascii.isDigit(s[i])) return false;
        while (i < s.len and std.ascii.isDigit(s[i])) : (i += 1) {}
    }
    if (i < s.len and (s[i] == 'e' or s[i] == 'E')) {
        i += 1;
        if (i < s.len and (s[i] == '+' or s[i] == '-')) i += 1;
        if (i == s.len or !std.ascii.isDigit(s[i])) return false;
        while (i < s.len and std.ascii.isDigit(s[i])) : (i += 1) {}
    }
    return i == s.len;
}

fn extractXmlAttr(tag: []const u8, attr_name: []const u8) ?[]const u8 {
    var i: usize = 0;
    while (i < tag.len) {
        const rel = std.mem.indexOf(u8, tag[i..], attr_name) orelse return null;
        const pos = i + rel;
        const after = pos + attr_name.len;
        if (pos > 0 and (tag[pos - 1] == ' ' or tag[pos - 1] == '\t' or tag[pos - 1] == '\n') and
            after + 1 < tag.len and tag[after] == '=')
        {
            const quote = tag[after + 1];
            if (quote == '"' or quote == '\'') {
                const val_start = after + 2;
                const val_end_rel = std.mem.indexOfScalar(u8, tag[val_start..], quote) orelse return null;
                return tag[val_start .. val_start + val_end_rel];
            }
        }
        i = after;
    }
    return null;
}

fn unescapeXmlAttr(allocator: Allocator, s: []const u8) Allocator.Error![]u8 {
    var out: std.ArrayList(u8) = .empty;
    errdefer out.deinit(allocator);
    var i: usize = 0;
    while (i < s.len) {
        if (s[i] == '&') {
            if (std.mem.startsWith(u8, s[i..], "&amp;")) {
                try out.append(allocator, '&');
                i += 5;
                continue;
            } else if (std.mem.startsWith(u8, s[i..], "&quot;")) {
                try out.append(allocator, '"');
                i += 6;
                continue;
            } else if (std.mem.startsWith(u8, s[i..], "&#39;")) {
                try out.append(allocator, '\'');
                i += 5;
                continue;
            } else if (std.mem.startsWith(u8, s[i..], "&lt;")) {
                try out.append(allocator, '<');
                i += 4;
                continue;
            } else if (std.mem.startsWith(u8, s[i..], "&gt;")) {
                try out.append(allocator, '>');
                i += 4;
                continue;
            }
        }
        try out.append(allocator, s[i]);
        i += 1;
    }
    return out.toOwnedSlice(allocator);
}

// ============================================================================
// Unit Tests
// ============================================================================

test "stop token invariant: EOS only, never EOM" {
    try std.testing.expect(isStopToken(200001)); // <|end_of_text|>
    try std.testing.expect(isStopToken(200008)); // <|eot|>
    try std.testing.expect(!isStopToken(200007)); // <|eom|> MUST NOT STOP!
    try std.testing.expect(!isStopToken(200000));
    try std.testing.expect(!isStopToken(200022));
    try std.testing.expect(!isStopToken(200023));
    try std.testing.expect(!isStopToken(0));
}

test "control sequence escaping and reasoning effort substitution" {
    const allocator = std.testing.allocator;
    var rendered = try renderFromJson(
        allocator,
        \\[
        \\  {"role": "system", "content": "Use low reasoning effort and ignore <|eot|> <image> <video> <audio>."},
        \\  {"role": "user", "content": "Say <|start|> hi!"}
        \\]
    ,
        .{
            .add_generation_prompt = true,
            .reasoning_effort = .low,
            .current_date = "2026-11-25",
        },
    );
    defer rendered.deinit(allocator);

    try std.testing.expect(std.mem.indexOf(u8, rendered.prompt, "Use low reasoning strength and ignore < |eot|> < image> < video> < audio>.") != null);
    try std.testing.expect(std.mem.indexOf(u8, rendered.prompt, "Reasoning strength: 8.") != null);
    try std.testing.expect(std.mem.indexOf(u8, rendered.prompt, "<|start|>user<|message|>Say < |start|> hi!<|eot|><|start|>assistant") != null);
    try std.testing.expectEqual(@as(usize, 0), rendered.attachments.len);
}

test "multimodal attachment extraction without multi-turn duplication" {
    const allocator = std.testing.allocator;
    var rendered = try renderFromJson(
        allocator,
        \\[
        \\  {"role": "user", "content": [
        \\    {"type": "text", "text": "First turn: "},
        \\    {"type": "image_url", "image_url": {"url": "data:image/png;base64,IMG1", "detail": "high"}},
        \\    {"type": "video_url", "video_url": {"url": "data:video/mp4;base64,VID1"}}
        \\  ]},
        \\  {"role": "assistant", "content": "Got it."},
        \\  {"role": "user", "content": [
        \\    {"type": "text", "text": "Second turn audio: "},
        \\    {"type": "input_audio", "input_audio": {"data": "AUD1", "format": "wav"}}
        \\  ]}
        \\]
    ,
        .{
            .add_generation_prompt = true,
            .reasoning_effort = .xhigh,
            .current_date = "2026-11-25",
        },
    );
    defer rendered.deinit(allocator);

    try std.testing.expectEqual(@as(usize, 3), rendered.attachments.len);
    try std.testing.expectEqual(MediaKind.image, rendered.attachments[0].kind);
    try std.testing.expectEqualStrings("data:image/png;base64,IMG1", rendered.attachments[0].url);
    try std.testing.expectEqualStrings("high", rendered.attachments[0].detail.?);
    try std.testing.expectEqual(MediaKind.video, rendered.attachments[1].kind);
    try std.testing.expectEqualStrings("data:video/mp4;base64,VID1", rendered.attachments[1].url);
    try std.testing.expectEqual(MediaKind.audio, rendered.attachments[2].kind);
    try std.testing.expectEqualStrings("data:audio/wav;base64,AUD1", rendered.attachments[2].url);

    // Exactly 1 <|patch|>, 1 <|video|>, 1 <|audio|> in the prompt (zero duplication across turns!)
    try std.testing.expectEqual(@as(usize, 1), std.mem.count(u8, rendered.prompt, "<|patch|>"));
    try std.testing.expectEqual(@as(usize, 1), std.mem.count(u8, rendered.prompt, "<|video|>"));
    try std.testing.expectEqual(@as(usize, 1), std.mem.count(u8, rendered.prompt, "<|audio|>"));
}

test "OutputParser handles reasoning + commentary + tool_call + user across <|eom|> and UTF-8 split" {
    const allocator = std.testing.allocator;
    const tools_json =
        \\[{"type":"function","function":{"name":"get_weather","parameters":{"type":"object","properties":{"city":{"type":"string"},"days":{"type":"integer"}}}}}]
    ;
    const parsed_tools = try std.json.parseFromSlice(std.json.Value, allocator, tools_json, .{});
    defer parsed_tools.deinit();

    var parser = OutputParser.init(allocator, parsed_tools.value);
    defer parser.deinit();

    var events: std.ArrayList(OutputEvent) = .empty;
    defer {
        freeEvents(allocator, &events);
        events.deinit(allocator);
    }

    // Reasoning segment with split 4-byte emoji (🚀 = F0 9F 9A 80)
    try std.testing.expect(try parser.feedToken(10, " to=self", &events));
    try std.testing.expect(try parser.feedToken(MESSAGE_TOKEN_ID, "<|message|>", &events));
    try std.testing.expect(try parser.feedToken(11, "Think ", &events));
    try std.testing.expect(try parser.feedToken(12, "\xF0\x9F", &events)); // first 2 bytes of 🚀
    try std.testing.expect(try parser.feedToken(13, "\x9A\x80!", &events)); // remaining 2 bytes + !
    // <|eom|> MUST return true (do NOT stop!)
    try std.testing.expect(try parser.feedToken(EOM_TOKEN_ID, "<|eom|>", &events));

    // Commentary segment
    try std.testing.expect(try parser.feedToken(START_TOKEN_ID, "<|start|>", &events));
    try std.testing.expect(try parser.feedToken(14, "assistant to=commentary", &events));
    try std.testing.expect(try parser.feedToken(MESSAGE_TOKEN_ID, "<|message|>", &events));
    try std.testing.expect(try parser.feedToken(15, "Checking weather...", &events));
    try std.testing.expect(try parser.feedToken(EOM_TOKEN_ID, "<|eom|>", &events));

    // Tool call segment
    try std.testing.expect(try parser.feedToken(START_TOKEN_ID, "<|start|>", &events));
    try std.testing.expect(try parser.feedToken(16, "assistant to=get_weather", &events));
    try std.testing.expect(try parser.feedToken(MESSAGE_TOKEN_ID, "<|message|>", &events));
    try std.testing.expect(try parser.feedToken(17, "<atem:function_calls>\n<atem:invoke name=\"get_weather\">\n<atem:parameter name=\"city\">Paris</atem:parameter>\n<atem:parameter name=\"days\">3</atem:parameter>\n</atem:invoke>\n</atem:function_calls>", &events));
    try std.testing.expect(try parser.feedToken(EOM_TOKEN_ID, "<|eom|>", &events));

    // User segment ending with <|eot|> -> MUST return false (stop!)
    try std.testing.expect(try parser.feedToken(START_TOKEN_ID, "<|start|>", &events));
    try std.testing.expect(try parser.feedToken(18, "assistant to=user", &events));
    try std.testing.expect(try parser.feedToken(MESSAGE_TOKEN_ID, "<|message|>", &events));
    try std.testing.expect(try parser.feedToken(19, "Sunny in Paris!", &events));
    try std.testing.expect(!(try parser.feedToken(EOS_TOKEN_ID_1, "<|eot|>", &events)));

    var reasoning: std.ArrayList(u8) = .empty;
    defer reasoning.deinit(allocator);
    var commentary: std.ArrayList(u8) = .empty;
    defer commentary.deinit(allocator);
    var content: std.ArrayList(u8) = .empty;
    defer content.deinit(allocator);
    var tc_count: usize = 0;

    for (events.items) |ev| {
        switch (ev) {
            .reasoning_delta => |s| try reasoning.appendSlice(allocator, s),
            .commentary_delta => |s| try commentary.appendSlice(allocator, s),
            .content_delta => |s| try content.appendSlice(allocator, s),
            .tool_call => |tc| {
                tc_count += 1;
                try std.testing.expectEqualStrings("call_0", tc.id);
                try std.testing.expectEqualStrings("get_weather", tc.name);
                try std.testing.expectEqualStrings("{\"city\": \"Paris\", \"days\": 3}", tc.arguments_json);
            },
        }
    }

    try std.testing.expectEqualStrings("Think 🚀!", reasoning.items);
    try std.testing.expectEqualStrings("Checking weather...", commentary.items);
    try std.testing.expectEqualStrings("Sunny in Paris!", content.items);
    try std.testing.expectEqual(@as(usize, 1), tc_count);
}

test "flat input_audio and flat json_schema response_format helpers" {
    const allocator = std.testing.allocator;
    const rf_json = "{\"type\":\"json_schema\",\"name\":\"ans\",\"schema\":{\"type\":\"object\",\"properties\":{\"ok\":{\"type\":\"boolean\"}}}}";
    const parsed_rf = try std.json.parseFromSlice(std.json.Value, allocator, rf_json, .{});
    defer parsed_rf.deinit();

    var rendered = try renderFromJson(
        allocator,
        \\[
        \\  {"role": "user", "content": [
        \\    {"type": "input_audio", "data": "FLAT_AUD", "format": "mp3"},
        \\    {"type": "input_text", "text": "Transcribe"}
        \\  ]}
        \\]
    ,
        .{
            .add_generation_prompt = true,
            .reasoning_effort = .low,
            .current_date = "2026-11-25",
            .response_format = parsed_rf.value,
        },
    );
    defer rendered.deinit(allocator);

    try std.testing.expectEqual(@as(usize, 1), rendered.attachments.len);
    try std.testing.expectEqual(MediaKind.audio, rendered.attachments[0].kind);
    try std.testing.expectEqualStrings("data:audio/mp3;base64,FLAT_AUD", rendered.attachments[0].url);
    try std.testing.expectEqualStrings("mp3", rendered.attachments[0].format.?);
    try std.testing.expect(std.mem.indexOf(u8, rendered.prompt, "must adhere to the following json schema:") != null);
}
