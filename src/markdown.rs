//! Markdown -> Telegram HTML renderer and fence-aware chunking utilities.
//!
//! Produces strictly balanced Telegram Bot API HTML (`parse_mode = "HTML"`):
//! - Escapes raw `&`, `<`, `>` outside tags (and `"` inside attributes) so arbitrary text/code
//!   cannot inject tags or trigger Telegram entity-parse errors.
//! - Supports fenced code blocks (` ```lang ` / `~~~lang`), inline code (`` `...` `` / `` ``...`` ``),
//!   headings (`#`..`######` -> `<b>`), horizontal rules, bullet lists (`-`/`*`/`+` -> `•`),
//!   blockquotes (`> ...` -> `<blockquote>`), links (`http://`, `https://`, `tg://` -> `<a href>`,
//!   while `file://` links render cleanly as `<code>label</code>` instead of broken `file://` hrefs),
//!   bold (`**`/`__`), italic (`*`/`_` with CommonMark intraword snake_case protection),
//!   bold+italic (`***`), and strikethrough (`~~`).
//! - Safely auto-closes unclosed fenced code blocks (e.g. mid-stream) and never emits unclosed
//!   or overlapping HTML tags.

const MAX_INLINE_DEPTH: usize = 16;

/// Escape HTML special characters for Telegram HTML text/code content.
pub fn escape_html_text(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    for c in s.chars() {
        push_escaped_char(&mut out, c);
    }
    out
}

/// Escape HTML special characters for double-quoted HTML attribute values (e.g. `href="..."`).
pub fn escape_html_attr(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    for c in s.chars() {
        match c {
            '&' => out.push_str("&amp;"),
            '<' => out.push_str("&lt;"),
            '>' => out.push_str("&gt;"),
            '"' => out.push_str("&quot;"),
            _ => out.push(c),
        }
    }
    out
}

/// Sanitize arbitrary or untrusted text for single-line Telegram alert fields rendered through
/// `markdown_to_telegram_html`:
/// - Replaces control characters, newlines, tabs, and backticks with spaces and collapses
///   whitespace to a single line.
/// - Truncates to `max_chars` Unicode scalar values (appending `…` when truncated).
/// - Backslash-escapes Markdown syntax metacharacters (`\`, `*`, `_`, `[`, `]`, `~`) so
///   attacker-controlled titles or details cannot forge links, emphasis, or multi-line actions.
pub fn sanitize_alert_field(raw: &str, max_chars: usize) -> String {
    let cleaned: String = raw
        .chars()
        .map(|c| {
            if c.is_control() || matches!(c, '`' | '\r' | '\n' | '\t') {
                ' '
            } else {
                c
            }
        })
        .collect();
    let collapsed = cleaned.split_whitespace().collect::<Vec<_>>().join(" ");
    let truncated = if collapsed.chars().count() <= max_chars {
        collapsed
    } else {
        let head: String = collapsed
            .chars()
            .take(max_chars.saturating_sub(1))
            .collect();
        format!("{head}…")
    };
    let mut escaped = String::with_capacity(truncated.len());
    for c in truncated.chars() {
        if matches!(c, '\\' | '*' | '_' | '[' | ']' | '~') {
            escaped.push('\\');
        }
        escaped.push(c);
    }
    escaped
}

#[inline]
fn push_escaped_char(out: &mut String, c: char) {
    match c {
        '&' => out.push_str("&amp;"),
        '<' => out.push_str("&lt;"),
        '>' => out.push_str("&gt;"),
        _ => out.push(c),
    }
}

#[derive(Debug, Clone)]
struct OpenFence {
    ch: char,
    len: usize,
    lang: String,
    header: String,
}

fn parse_opening_fence(line: &str) -> Option<OpenFence> {
    let trimmed = line.trim_start();
    let first = trimmed.chars().next()?;
    if first != '`' && first != '~' {
        return None;
    }
    let fence_len = trimmed.chars().take_while(|&c| c == first).count();
    if fence_len < 3 {
        return None;
    }
    let rest = &trimmed[fence_len..];
    // Per CommonMark, a backtick code fence info string cannot contain backticks
    // (e.g. single-line inline code `` ```foo``` `` is NOT a fenced block).
    if first == '`' && rest.contains('`') {
        return None;
    }
    let raw_lang = rest
        .trim()
        .split(|c: char| c.is_whitespace() || c == ',')
        .next()
        .unwrap_or("");
    let lang: String = raw_lang
        .chars()
        .filter(|c| c.is_ascii_alphanumeric() || matches!(c, '_' | '-' | '+' | '#' | '.'))
        .collect();
    let fence_prefix: String = std::iter::repeat_n(first, fence_len).collect();
    let header = if lang.is_empty() {
        fence_prefix
    } else {
        format!("{fence_prefix}{lang}")
    };
    Some(OpenFence {
        ch: first,
        len: fence_len,
        lang,
        header,
    })
}

fn is_closing_fence(line: &str, open: &OpenFence) -> bool {
    let trimmed = line.trim();
    if trimmed.is_empty() {
        return false;
    }
    let count = trimmed.chars().count();
    count >= open.len && trimmed.chars().all(|c| c == open.ch)
}

fn emit_code_block(out: &mut String, lang: &str, code_buf: &str) {
    let body = code_buf.strip_suffix('\n').unwrap_or(code_buf);
    if lang.is_empty() {
        out.push_str("<pre><code>");
    } else {
        out.push_str("<pre><code class=\"language-");
        out.push_str(&escape_html_attr(lang));
        out.push_str("\">");
    }
    out.push_str(&escape_html_text(body));
    out.push_str("</code></pre>");
}

/// Convert standard LLM/GFM Markdown into strictly valid, balanced Telegram HTML.
pub fn markdown_to_telegram_html(input: &str) -> String {
    let normalized = input.replace("\r\n", "\n");
    let mut out_blocks: Vec<String> = Vec::new();
    let mut open_fence: Option<OpenFence> = None;
    let mut code_buf = String::new();
    let mut quote_lines: Vec<String> = Vec::new();

    let flush_quote = |quote_lines: &mut Vec<String>, out_blocks: &mut Vec<String>| {
        if quote_lines.is_empty() {
            return;
        }
        let rendered_lines: Vec<String> = quote_lines
            .drain(..)
            .map(|l| render_non_quote_line(&l))
            .collect();
        out_blocks.push(format!("<blockquote>{}</blockquote>", rendered_lines.join("\n")));
    };

    for line in normalized.split('\n') {
        if let Some(ref fence) = open_fence {
            if is_closing_fence(line, fence) {
                let mut block = String::new();
                emit_code_block(&mut block, &fence.lang, &code_buf);
                out_blocks.push(block);
                code_buf.clear();
                open_fence = None;
            } else {
                code_buf.push_str(line);
                code_buf.push('\n');
            }
            continue;
        }

        if let Some(fence) = parse_opening_fence(line) {
            flush_quote(&mut quote_lines, &mut out_blocks);
            open_fence = Some(fence);
            code_buf.clear();
            continue;
        }

        if let Some(quoted) = strip_blockquote_prefix(line) {
            quote_lines.push(quoted.to_string());
            continue;
        }

        flush_quote(&mut quote_lines, &mut out_blocks);
        out_blocks.push(render_non_quote_line(line));
    }

    flush_quote(&mut quote_lines, &mut out_blocks);

    // Mid-stream / unclosed code fence: still emit valid balanced Telegram HTML.
    if let Some(fence) = open_fence {
        let mut block = String::new();
        emit_code_block(&mut block, &fence.lang, &code_buf);
        out_blocks.push(block);
    }

    out_blocks.join("\n").trim_end_matches('\n').to_string()
}

fn strip_blockquote_prefix(line: &str) -> Option<&str> {
    let trimmed = line.trim_start();
    let mut rest = trimmed.strip_prefix('>')?;
    if let Some(after_space) = rest.strip_prefix(' ') {
        rest = after_space;
    }
    // Telegram HTML forbids nested <blockquote>; flatten nested `> >` prefixes cleanly.
    while let Some(nested) = rest.trim_start().strip_prefix('>') {
        rest = nested.strip_prefix(' ').unwrap_or(nested);
    }
    Some(rest)
}

fn is_horizontal_rule(line: &str) -> bool {
    let trimmed = line.trim();
    let mut marker: Option<char> = None;
    let mut count = 0usize;
    for c in trimmed.chars() {
        if c == ' ' || c == '\t' {
            continue;
        }
        if !matches!(c, '-' | '*' | '_') {
            return false;
        }
        match marker {
            None => {
                marker = Some(c);
                count = 1;
            }
            Some(m) if m == c => count += 1,
            Some(_) => return false,
        }
    }
    count >= 3
}

fn parse_atx_heading(line: &str) -> Option<&str> {
    let trimmed = line.trim_start();
    let hashes = trimmed.chars().take_while(|&c| c == '#').count();
    if hashes == 0 || hashes > 6 {
        return None;
    }
    let after = &trimmed[hashes..];
    if !after.starts_with(' ') && !after.starts_with('\t') {
        return None;
    }
    let mut content = after.trim();
    // Strip optional closing ATX `#` sequence preceded by whitespace.
    let without_trailing_hashes = content.trim_end_matches('#');
    if without_trailing_hashes.len() < content.len()
        && (without_trailing_hashes.is_empty()
            || without_trailing_hashes.ends_with(' ')
            || without_trailing_hashes.ends_with('\t'))
    {
        content = without_trailing_hashes.trim_end();
    }
    if content.is_empty() {
        return None;
    }
    Some(content)
}

fn parse_bullet_item(line: &str) -> Option<(usize, &str)> {
    let indent = line.chars().take_while(|&c| c == ' ').count();
    let rest = &line[indent..];
    let mut chars = rest.chars();
    let marker = chars.next()?;
    if !matches!(marker, '-' | '*' | '+') {
        return None;
    }
    let next = chars.next()?;
    if next != ' ' && next != '\t' {
        return None;
    }
    let item_text = rest[marker.len_utf8() + next.len_utf8()..].trim_start();
    Some((indent, item_text))
}

fn render_non_quote_line(line: &str) -> String {
    if is_horizontal_rule(line) {
        return "──────────".to_string();
    }
    if let Some(heading) = parse_atx_heading(line) {
        let ctx = InlineCtx {
            in_bold: true,
            ..InlineCtx::default()
        };
        return format!("<b>{}</b>", render_inline(heading, ctx));
    }
    if let Some((indent, item)) = parse_bullet_item(line) {
        let norm_indent = " ".repeat((indent / 2).min(3) * 2);
        return format!("{norm_indent}• {}", render_inline(item, InlineCtx::default()));
    }
    render_inline(line, InlineCtx::default())
}

#[derive(Debug, Clone, Copy, Default)]
struct InlineCtx {
    in_bold: bool,
    in_italic: bool,
    in_strike: bool,
    in_link: bool,
    depth: usize,
}

fn render_inline(text: &str, ctx: InlineCtx) -> String {
    let chars: Vec<char> = text.chars().collect();
    render_inline_slice(&chars, None, ctx)
}

fn is_escapable_punct(c: char) -> bool {
    matches!(
        c,
        '\\' | '`'
            | '*'
            | '_'
            | '{'
            | '}'
            | '['
            | ']'
            | '('
            | ')'
            | '#'
            | '+'
            | '-'
            | '.'
            | '!'
            | '~'
            | '|'
    )
}

fn render_inline_slice(chars: &[char], prev_char: Option<char>, ctx: InlineCtx) -> String {
    if ctx.depth >= MAX_INLINE_DEPTH {
        let mut out = String::with_capacity(chars.len());
        for &c in chars {
            push_escaped_char(&mut out, c);
        }
        return out;
    }

    let mut out = String::with_capacity(chars.len() + 16);
    let mut i = 0usize;

    while i < chars.len() {
        let cur_prev = if i > 0 { Some(chars[i - 1]) } else { prev_char };

        // 1. Backslash escape of ASCII markdown punctuation
        if chars[i] == '\\' && i + 1 < chars.len() && is_escapable_punct(chars[i + 1]) {
            push_escaped_char(&mut out, chars[i + 1]);
            i += 2;
            continue;
        }

        // 2. Inline code span (`...` or ``...``)
        if chars[i] == '`' {
            let tick_len = count_run(chars, i, '`');
            if let Some(close) = find_closing_backticks(chars, i + tick_len, tick_len) {
                let mut content = &chars[i + tick_len..close];
                if tick_len >= 2
                    && content.len() >= 2
                    && content.first() == Some(&' ')
                    && content.last() == Some(&' ')
                    && content.iter().any(|&c| c != ' ')
                {
                    content = &content[1..content.len() - 1];
                }
                out.push_str("<code>");
                for &c in content {
                    push_escaped_char(&mut out, c);
                }
                out.push_str("</code>");
                i = close + tick_len;
                continue;
            }
            for _ in 0..tick_len {
                out.push('`');
            }
            i += tick_len;
            continue;
        }

        // 3. Markdown links `[label](url)` and images `![alt](url)`
        if chars[i] == '[' || (chars[i] == '!' && chars.get(i + 1) == Some(&'[')) {
            if let Some(parsed) = try_parse_link(chars, i) {
                render_parsed_link(&mut out, &parsed, ctx);
                i = parsed.next_i;
                continue;
            }
        }

        // 4. Bold + Italic `***...***`
        if starts_with_run(chars, i, '*', 3) && chars.get(i + 3) != Some(&'*') {
            if let Some(&next_ch) = chars.get(i + 3) {
                if !next_ch.is_whitespace() && next_ch != '*' {
                    if let Some(close) = find_closing_triple(chars, i + 3, '*') {
                        let inner_ctx = InlineCtx {
                            in_bold: true,
                            in_italic: true,
                            depth: ctx.depth + 1,
                            ..ctx
                        };
                        let inner = render_inline_slice(&chars[i + 3..close], None, inner_ctx);
                        wrap_bold_italic(&mut out, &inner, ctx.in_bold, ctx.in_italic);
                        i = close + 3;
                        continue;
                    }
                }
            }
        }

        // 5. Bold `**...**`
        if starts_with_run(chars, i, '*', 2) {
            if let Some(&next_ch) = chars.get(i + 2) {
                if !next_ch.is_whitespace() && next_ch != '*' {
                    if let Some(close) = find_closing_double_star(chars, i + 2) {
                        let inner_ctx = InlineCtx {
                            in_bold: true,
                            depth: ctx.depth + 1,
                            ..ctx
                        };
                        let inner = render_inline_slice(&chars[i + 2..close], None, inner_ctx);
                        if ctx.in_bold {
                            out.push_str(&inner);
                        } else {
                            out.push_str("<b>");
                            out.push_str(&inner);
                            out.push_str("</b>");
                        }
                        i = close + 2;
                        continue;
                    }
                }
            }
        }

        // 6. Bold `__...__` (with word-boundary guard so snake_case / dunder words stay intact)
        if starts_with_run(chars, i, '_', 2)
            && chars.get(i + 2) != Some(&'_')
            && !is_word_char(cur_prev)
        {
            if let Some(&next_ch) = chars.get(i + 2) {
                if !next_ch.is_whitespace() && next_ch != '_' {
                    if let Some(close) = find_closing_double_underscore(chars, i + 2) {
                        let inner_ctx = InlineCtx {
                            in_bold: true,
                            depth: ctx.depth + 1,
                            ..ctx
                        };
                        let inner = render_inline_slice(&chars[i + 2..close], None, inner_ctx);
                        if ctx.in_bold {
                            out.push_str(&inner);
                        } else {
                            out.push_str("<b>");
                            out.push_str(&inner);
                            out.push_str("</b>");
                        }
                        i = close + 2;
                        continue;
                    }
                }
            }
        }

        // 7. Strikethrough `~~...~~`
        if starts_with_run(chars, i, '~', 2) {
            if let Some(&next_ch) = chars.get(i + 2) {
                if !next_ch.is_whitespace() && next_ch != '~' {
                    if let Some(close) = find_closing_double_tilde(chars, i + 2) {
                        let inner_ctx = InlineCtx {
                            in_strike: true,
                            depth: ctx.depth + 1,
                            ..ctx
                        };
                        let inner = render_inline_slice(&chars[i + 2..close], None, inner_ctx);
                        if ctx.in_strike {
                            out.push_str(&inner);
                        } else {
                            out.push_str("<s>");
                            out.push_str(&inner);
                            out.push_str("</s>");
                        }
                        i = close + 2;
                        continue;
                    }
                }
            }
        }

        // 8. Italic `*...*`
        if chars[i] == '*' && chars.get(i + 1) != Some(&'*') {
            if let Some(&next_ch) = chars.get(i + 1) {
                if !next_ch.is_whitespace() && next_ch != '*' {
                    if let Some(close) = find_closing_single_star(chars, i + 1) {
                        let inner_ctx = InlineCtx {
                            in_italic: true,
                            depth: ctx.depth + 1,
                            ..ctx
                        };
                        let inner = render_inline_slice(&chars[i + 1..close], None, inner_ctx);
                        if ctx.in_italic {
                            out.push_str(&inner);
                        } else {
                            out.push_str("<i>");
                            out.push_str(&inner);
                            out.push_str("</i>");
                        }
                        i = close + 1;
                        continue;
                    }
                }
            }
        }

        // 9. Italic `_..._` (CommonMark intraword guard: never italicizes snake_case!)
        if chars[i] == '_' && chars.get(i + 1) != Some(&'_') && !is_word_char(cur_prev) {
            if let Some(&next_ch) = chars.get(i + 1) {
                if !next_ch.is_whitespace() && next_ch != '_' {
                    if let Some(close) = find_closing_single_underscore(chars, i + 1) {
                        let inner_ctx = InlineCtx {
                            in_italic: true,
                            depth: ctx.depth + 1,
                            ..ctx
                        };
                        let inner = render_inline_slice(&chars[i + 1..close], None, inner_ctx);
                        if ctx.in_italic {
                            out.push_str(&inner);
                        } else {
                            out.push_str("<i>");
                            out.push_str(&inner);
                            out.push_str("</i>");
                        }
                        i = close + 1;
                        continue;
                    }
                }
            }
        }

        push_escaped_char(&mut out, chars[i]);
        i += 1;
    }

    out
}

fn wrap_bold_italic(out: &mut String, inner: &str, in_bold: bool, in_italic: bool) {
    if !in_bold {
        out.push_str("<b>");
    }
    if !in_italic {
        out.push_str("<i>");
    }
    out.push_str(inner);
    if !in_italic {
        out.push_str("</i>");
    }
    if !in_bold {
        out.push_str("</b>");
    }
}

#[inline]
fn is_word_char(c: Option<char>) -> bool {
    c.is_some_and(|ch| ch.is_alphanumeric())
}

#[inline]
fn count_run(chars: &[char], start: usize, ch: char) -> usize {
    chars[start..].iter().take_while(|&&c| c == ch).count()
}

#[inline]
fn starts_with_run(chars: &[char], start: usize, ch: char, len: usize) -> bool {
    start + len <= chars.len() && chars[start..start + len].iter().all(|&c| c == ch)
}

fn find_closing_backticks(chars: &[char], from: usize, tick_len: usize) -> Option<usize> {
    let mut j = from;
    while j < chars.len() {
        if chars[j] == '`' {
            let run = count_run(chars, j, '`');
            if run == tick_len {
                return Some(j);
            }
            j += run;
            continue;
        }
        j += 1;
    }
    None
}

/// Advance past an inline code span starting at `j` (if closed) or past the backtick run.
fn skip_code_span(chars: &[char], j: usize) -> usize {
    let tick_len = count_run(chars, j, '`');
    if let Some(close) = find_closing_backticks(chars, j + tick_len, tick_len) {
        close + tick_len
    } else {
        j + tick_len
    }
}

fn find_closing_triple(chars: &[char], from: usize, ch: char) -> Option<usize> {
    let mut j = from;
    while j + 2 < chars.len() {
        if chars[j] == '\\' && j + 1 < chars.len() {
            j += 2;
            continue;
        }
        if chars[j] == '`' {
            j = skip_code_span(chars, j);
            continue;
        }
        if starts_with_run(chars, j, ch, 3) && j > from && !chars[j - 1].is_whitespace() {
            return Some(j);
        }
        j += 1;
    }
    None
}

fn find_closing_double_star(chars: &[char], from: usize) -> Option<usize> {
    let mut j = from;
    let mut open_single_star = false;
    while j + 1 < chars.len() {
        if chars[j] == '\\' && j + 1 < chars.len() {
            j += 2;
            continue;
        }
        if chars[j] == '`' {
            j = skip_code_span(chars, j);
            continue;
        }
        if chars[j] == '*' {
            let run = count_run(chars, j, '*');
            if run == 1 {
                if !open_single_star {
                    if chars.get(j + 1).is_some_and(|c| !c.is_whitespace()) {
                        open_single_star = true;
                    }
                } else if j > from && !chars[j - 1].is_whitespace() {
                    open_single_star = false;
                }
                j += 1;
                continue;
            }
            if run >= 2 && j > from && !chars[j - 1].is_whitespace() {
                // Handle `**bold *italic***`: first `*` closes italic, next `**` closes bold.
                if run == 3 && open_single_star {
                    return Some(j + 1);
                }
                return Some(j);
            }
            j += run;
            continue;
        }
        j += 1;
    }
    None
}

fn find_closing_double_underscore(chars: &[char], from: usize) -> Option<usize> {
    let mut j = from;
    while j + 1 < chars.len() {
        if chars[j] == '\\' && j + 1 < chars.len() {
            j += 2;
            continue;
        }
        if chars[j] == '`' {
            j = skip_code_span(chars, j);
            continue;
        }
        if starts_with_run(chars, j, '_', 2)
            && j > from
            && !chars[j - 1].is_whitespace()
            && !is_word_char(chars.get(j + 2).copied())
        {
            return Some(j);
        }
        j += 1;
    }
    None
}

fn find_closing_double_tilde(chars: &[char], from: usize) -> Option<usize> {
    let mut j = from;
    while j + 1 < chars.len() {
        if chars[j] == '\\' && j + 1 < chars.len() {
            j += 2;
            continue;
        }
        if chars[j] == '`' {
            j = skip_code_span(chars, j);
            continue;
        }
        if starts_with_run(chars, j, '~', 2) && j > from && !chars[j - 1].is_whitespace() {
            return Some(j);
        }
        j += 1;
    }
    None
}

fn find_closing_single_star(chars: &[char], from: usize) -> Option<usize> {
    let mut j = from;
    let mut in_double = false;
    while j < chars.len() {
        if chars[j] == '\\' && j + 1 < chars.len() {
            j += 2;
            continue;
        }
        if chars[j] == '`' {
            j = skip_code_span(chars, j);
            continue;
        }
        if chars[j] == '*' {
            let run = count_run(chars, j, '*');
            if run == 1 {
                if !in_double && j > from && !chars[j - 1].is_whitespace() {
                    return Some(j);
                }
                j += 1;
                continue;
            }
            if run == 2 {
                in_double = !in_double;
                j += 2;
                continue;
            }
            if run == 3 && in_double && j > from && !chars[j - 1].is_whitespace() {
                // Handle `*italic **bold***`: first `**` closes bold, third `*` closes italic.
                return Some(j + 2);
            }
            j += run;
            continue;
        }
        j += 1;
    }
    None
}

fn find_closing_single_underscore(chars: &[char], from: usize) -> Option<usize> {
    let mut j = from;
    while j < chars.len() {
        if chars[j] == '\\' && j + 1 < chars.len() {
            j += 2;
            continue;
        }
        if chars[j] == '`' {
            j = skip_code_span(chars, j);
            continue;
        }
        if chars[j] == '_' {
            let run = count_run(chars, j, '_');
            if run == 1
                && j > from
                && !chars[j - 1].is_whitespace()
                && !is_word_char(chars.get(j + 1).copied())
            {
                return Some(j);
            }
            j += run;
            continue;
        }
        j += 1;
    }
    None
}

struct ParsedLink<'a> {
    label: &'a [char],
    url: String,
    next_i: usize,
}

fn try_parse_link<'a>(chars: &'a [char], start: usize) -> Option<ParsedLink<'a>> {
    let bracket_start = if chars[start] == '!' {
        if chars.get(start + 1) != Some(&'[') {
            return None;
        }
        start + 1
    } else if chars[start] == '[' {
        start
    } else {
        return None;
    };

    // Find matching `]` allowing nested `[...]` and skipping code spans/escapes.
    let mut j = bracket_start + 1;
    let mut bracket_depth = 1usize;
    let mut close_bracket = None;
    while j < chars.len() {
        if chars[j] == '\\' && j + 1 < chars.len() {
            j += 2;
            continue;
        }
        if chars[j] == '`' {
            j = skip_code_span(chars, j);
            continue;
        }
        match chars[j] {
            '[' => bracket_depth += 1,
            ']' => {
                bracket_depth -= 1;
                if bracket_depth == 0 {
                    close_bracket = Some(j);
                    break;
                }
            }
            _ => {}
        }
        j += 1;
    }
    let close_bracket = close_bracket?;
    if chars.get(close_bracket + 1) != Some(&'(') {
        return None;
    }

    // Find matching `)` allowing balanced parentheses inside URLs (e.g. Wikipedia links).
    let mut k = close_bracket + 2;
    let mut paren_depth = 1usize;
    let mut close_paren = None;
    while k < chars.len() {
        if chars[k] == '\\' && k + 1 < chars.len() {
            k += 2;
            continue;
        }
        match chars[k] {
            '(' => paren_depth += 1,
            ')' => {
                paren_depth -= 1;
                if paren_depth == 0 {
                    close_paren = Some(k);
                    break;
                }
            }
            _ => {}
        }
        k += 1;
    }
    let close_paren = close_paren?;

    let raw_dest: String = chars[close_bracket + 2..close_paren].iter().collect();
    let trimmed = raw_dest.trim();
    let url = if let Some(inner) = trimmed.strip_prefix('<') {
        inner.split('>').next().unwrap_or("").trim().to_string()
    } else {
        trimmed
            .split_whitespace()
            .next()
            .unwrap_or("")
            .to_string()
    };

    Some(ParsedLink {
        label: &chars[bracket_start + 1..close_bracket],
        url,
        next_i: close_paren + 1,
    })
}

fn is_allowed_telegram_href(url: &str) -> bool {
    if url.is_empty() || url.chars().any(|c| c.is_whitespace() || c.is_control()) {
        return false;
    }
    let lower = url.to_ascii_lowercase();
    (lower.starts_with("http://") && url.len() > 7)
        || (lower.starts_with("https://") && url.len() > 8)
        || (lower.starts_with("tg://") && url.len() > 5)
}

fn render_parsed_link(out: &mut String, parsed: &ParsedLink<'_>, ctx: InlineCtx) {
    let lower_url = parsed.url.to_ascii_lowercase();

    if is_allowed_telegram_href(&parsed.url) && !ctx.in_link {
        let label_ctx = InlineCtx {
            in_link: true,
            depth: ctx.depth + 1,
            ..ctx
        };
        let rendered_label = render_inline_slice(parsed.label, None, label_ctx);
        let display = if rendered_label.is_empty() {
            escape_html_text(&parsed.url)
        } else {
            rendered_label
        };
        out.push_str("<a href=\"");
        out.push_str(&escape_html_attr(&parsed.url));
        out.push_str("\">");
        out.push_str(&display);
        out.push_str("</a>");
        return;
    }

    // Telegram rejects `file://` URLs; render cleanly as `<code>label</code>` without any href.
    if lower_url.starts_with("file://") {
        let raw_label: String = parsed.label.iter().collect();
        let clean = raw_label.trim();
        let inner = clean
            .strip_prefix('`')
            .and_then(|s| s.strip_suffix('`'))
            .unwrap_or(clean);
        if !inner.is_empty() {
            out.push_str("<code>");
            out.push_str(&escape_html_text(inner));
            out.push_str("</code>");
        }
        return;
    }

    // Any other non-HTTP/tg scheme (javascript:, relative path, etc.): render label text safely.
    let label_ctx = InlineCtx {
        depth: ctx.depth + 1,
        ..ctx
    };
    let rendered = render_inline_slice(parsed.label, None, label_ctx);
    out.push_str(&rendered);
}

fn fence_state_after(segment: &str) -> Option<OpenFence> {
    let mut state: Option<OpenFence> = None;
    for line in segment.split('\n') {
        if let Some(ref open) = state {
            if is_closing_fence(line, open) {
                state = None;
            }
        } else if let Some(fence) = parse_opening_fence(line) {
            state = Some(fence);
        }
    }
    state
}

/// Split Markdown text at clean boundaries (`\n\n`, `\n`, space) while keeping every chunk
/// `<= max_chars` chars AND cleanly closing/reopening any fenced code block that crosses a chunk boundary.
pub fn split_markdown_chunks(text: &str, max_chars: usize) -> Vec<String> {
    if text.trim().is_empty() {
        return vec!["(empty response)".to_string()];
    }
    let limit = max_chars.max(1);
    let normalized = text.replace("\r\n", "\n");
    if normalized.chars().count() <= limit {
        return vec![normalized];
    }

    let mut chunks: Vec<String> = Vec::new();
    let mut remaining = normalized;
    let mut reopened_prefix_chars = 0usize;

    while remaining.chars().count() > limit {
        let mut effective_limit = limit;
        let (piece_str, split_at, end_fence) = loop {
            let byte_cut = char_to_byte_index(&remaining, effective_limit);
            let window = &remaining[..byte_cut];
            let min_split = (byte_cut / 2).max(char_to_byte_index(
                &remaining,
                reopened_prefix_chars.saturating_add(1).min(effective_limit),
            ));

            let split_at = window
                .rfind("\n\n")
                .filter(|&p| p >= min_split)
                .or_else(|| window.rfind('\n').filter(|&p| p >= min_split))
                .or_else(|| window.rfind(' ').filter(|&p| p >= min_split))
                .unwrap_or(byte_cut);

            let piece = &remaining[..split_at];
            let fence = fence_state_after(piece);

            if let Some(ref open) = fence {
                let close_overhead = 1 + open.len; // "\n" + "```"
                let trimmed_len = piece.trim_end_matches('\n').chars().count();
                if trimmed_len + close_overhead <= limit || effective_limit <= close_overhead + 1 {
                    break (piece, split_at, fence);
                }
                effective_limit = effective_limit.saturating_sub(close_overhead).max(1);
                continue;
            }
            break (piece, split_at, None);
        };

        let mut chunk = piece_str.trim_end_matches('\n').to_string();
        let rest_raw = remaining[split_at..].trim_start_matches('\n');

        if let Some(open) = end_fence {
            let close_fence: String = std::iter::repeat_n(open.ch, open.len).collect();
            chunk.push('\n');
            chunk.push_str(&close_fence);
            chunks.push(chunk);

            // If the very next line in `rest_raw` is just the original closing fence,
            // consume it instead of emitting an empty reopened code block.
            let next_first_line = rest_raw.split('\n').next().unwrap_or("");
            if is_closing_fence(next_first_line, &open) {
                let after_close = rest_raw
                    .strip_prefix(next_first_line)
                    .unwrap_or("")
                    .trim_start_matches('\n');
                remaining = after_close.to_string();
                reopened_prefix_chars = 0;
            } else if !rest_raw.is_empty() && open.header.chars().count() + 2 < limit {
                let prefix = format!("{}\n", open.header);
                reopened_prefix_chars = prefix.chars().count();
                remaining = format!("{prefix}{rest_raw}");
            } else {
                remaining = rest_raw.to_string();
                reopened_prefix_chars = 0;
            }
        } else {
            chunks.push(chunk.trim_end().to_string());
            remaining = rest_raw.to_string();
            reopened_prefix_chars = 0;
        }
    }

    if !remaining.trim().is_empty() {
        chunks.push(remaining);
    }

    if chunks.is_empty() {
        vec!["(empty response)".to_string()]
    } else {
        chunks
    }
}

/// Split Markdown into chunks such that EVERY chunk converts via [`markdown_to_telegram_html`]
/// into strictly `<= max_html_chars` characters of balanced Telegram HTML.
pub fn split_markdown_for_telegram_html(text: &str, max_html_chars: usize) -> Vec<String> {
    if text.trim().is_empty() {
        return vec!["(empty response)".to_string()];
    }
    let max_html = max_html_chars.max(64);
    let initial_raw_limit = max_html.min(crate::telegram::TELEGRAM_CHUNK_MAX_CHARS);
    let initial = split_markdown_chunks(text, initial_raw_limit);
    let mut out = Vec::with_capacity(initial.len());
    for chunk in initial {
        fit_chunk_within_html_limit(chunk, max_html, &mut out);
    }
    out
}

fn fit_chunk_within_html_limit(chunk: String, max_html: usize, out: &mut Vec<String>) {
    let html_len = markdown_to_telegram_html(&chunk).chars().count();
    if html_len <= max_html {
        out.push(chunk);
        return;
    }

    let raw_len = chunk.chars().count();
    if raw_len <= 1 {
        out.push(chunk);
        return;
    }

    // Estimate a tighter raw budget proportional to the HTML expansion ratio.
    let scaled = (raw_len.saturating_mul(max_html)) / html_len.max(1);
    let cap = (raw_len * 4) / 5;
    let next_limit = scaled.min(cap).min(raw_len - 1).max(16);

    let sub_chunks = if next_limit < raw_len {
        split_markdown_chunks(&chunk, next_limit)
    } else {
        Vec::new()
    };

    if sub_chunks.len() > 1 && sub_chunks.iter().all(|s| s.chars().count() < raw_len) {
        for sub in sub_chunks {
            fit_chunk_within_html_limit(sub, max_html, out);
        }
    } else {
        // Hard-split at midpoint char boundary to guarantee progress even on pathological lines.
        let mid_chars = raw_len / 2;
        let mid_byte = char_to_byte_index(&chunk, mid_chars);
        let left = chunk[..mid_byte].to_string();
        let right = chunk[mid_byte..].to_string();
        if !left.is_empty() {
            fit_chunk_within_html_limit(left, max_html, out);
        }
        if !right.is_empty() {
            fit_chunk_within_html_limit(right, max_html, out);
        }
    }
}

/// Build a streaming preview string (with `▍` cursor or `…` truncation) whose rendered
/// Telegram HTML is guaranteed to be balanced and `<= max_html_chars` chars.
pub fn truncate_streaming_preview(raw_text: &str, max_html_chars: usize) -> String {
    let trimmed = raw_text.trim();
    let max_html = max_html_chars.max(64);
    let max_raw_initial = max_html.saturating_sub(256).max(64);
    let total_chars = trimmed.chars().count();

    let (mut take_chars, is_truncated) = if total_chars > max_raw_initial {
        (max_raw_initial, true)
    } else {
        (total_chars, false)
    };

    for _ in 0..8 {
        let prefix: String = trimmed.chars().take(take_chars).collect();
        let last_line = prefix.rsplit('\n').next().unwrap_or("").trim_start();
        let ends_with_fence_line =
            last_line.starts_with("```") || last_line.starts_with("~~~");

        let candidate = if is_truncated || take_chars < total_chars {
            if ends_with_fence_line {
                format!("{prefix}\n…")
            } else {
                format!("{prefix}…")
            }
        } else if ends_with_fence_line {
            format!("{prefix}\n▍")
        } else {
            format!("{prefix} ▍")
        };

        let html_len = markdown_to_telegram_html(&candidate).chars().count();
        if html_len <= max_html || take_chars <= 16 {
            return candidate;
        }
        take_chars = ((take_chars * max_html) / html_len.max(1))
            .min(take_chars.saturating_sub(1))
            .max(16);
    }

    let fallback: String = trimmed.chars().take(take_chars).collect();
    format!("{fallback}…")
}

fn char_to_byte_index(s: &str, char_pos: usize) -> usize {
    s.char_indices()
        .nth(char_pos)
        .map(|(idx, _)| idx)
        .unwrap_or(s.len())
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Simple HTML tag stack validator ensuring balanced Telegram-supported tags and zero raw `<`/`>`.
    fn assert_valid_balanced_telegram_html(html: &str) {
        let bytes = html.as_bytes();
        let mut i = 0;
        let mut stack: Vec<String> = Vec::new();
        let allowed = ["b", "i", "s", "code", "pre", "a", "blockquote", "u"];

        while i < bytes.len() {
            if bytes[i] == b'<' {
                let end = html[i..]
                    .find('>')
                    .map(|off| i + off)
                    .unwrap_or_else(|| panic!("Unclosed '<' in HTML: {html}"));
                let tag_body = &html[i + 1..end];
                if let Some(close_name) = tag_body.strip_prefix('/') {
                    let top = stack
                        .pop()
                        .unwrap_or_else(|| panic!("Unexpected closing </{close_name}> in: {html}"));
                    assert_eq!(
                        top, close_name,
                        "Mismatched closing tag </{close_name}> for <{top}> in: {html}"
                    );
                } else {
                    let tag_name = tag_body.split_whitespace().next().unwrap_or("");
                    assert!(
                        allowed.contains(&tag_name),
                        "Unsupported Telegram HTML tag <{tag_name}> in: {html}"
                    );
                    if tag_name == "a" {
                        assert!(
                            !tag_body.to_ascii_lowercase().contains("href=\"file://"),
                            "Forbidden file:// href emitted in: {html}"
                        );
                    }
                    stack.push(tag_name.to_string());
                }
                i = end + 1;
                continue;
            }
            assert_ne!(
                bytes[i], b'>',
                "Unescaped '>' outside tag at byte {i} in: {html}"
            );
            i += 1;
        }
        assert!(
            stack.is_empty(),
            "Unclosed Telegram HTML tags {stack:?} in: {html}"
        );
    }

    #[test]
    fn renders_bold_italic_strikethrough_and_nested_spans() {
        let md = "Normal **bold**, *italic*, _also italic_, ~~gone~~, ***both***, and **bold with `code` and *italic***!";
        let html = markdown_to_telegram_html(md);
        assert_valid_balanced_telegram_html(&html);
        assert_eq!(
            html,
            "Normal <b>bold</b>, <i>italic</i>, <i>also italic</i>, <s>gone</s>, <b><i>both</i></b>, and <b>bold with <code>code</code> and <i>italic</i></b>!"
        );
    }

    #[test]
    fn preserves_snake_case_and_math_stars() {
        let md = "Check foo_bar_baz, MAX_ATTACHMENT_BYTES, my_var_name, and 2 * 3 * 4 vs _real italic_ and (_paren_).";
        let html = markdown_to_telegram_html(md);
        assert_valid_balanced_telegram_html(&html);
        assert_eq!(
            html,
            "Check foo_bar_baz, MAX_ATTACHMENT_BYTES, my_var_name, and 2 * 3 * 4 vs <i>real italic</i> and (<i>paren</i>)."
        );
    }

    #[test]
    fn renders_inline_code_and_fenced_code_with_html_escaping() {
        let md = "Inline `<script>&` and `` code with `tick` `` and ```inline```:\n```rust\nfn main() {\n    let x = a < b && c > d;\n    let s = \"**not bold**\";\n}\n```\n~~~bash\necho \"a & b\"\n~~~";
        let html = markdown_to_telegram_html(md);
        assert_valid_balanced_telegram_html(&html);
        assert!(html.contains("<code>&lt;script&gt;&amp;</code>"));
        assert!(html.contains("<code>code with `tick`</code>"));
        assert!(html.contains("<code>inline</code>"));
        assert!(html.contains("<pre><code class=\"language-rust\">fn main() {\n    let x = a &lt; b &amp;&amp; c &gt; d;\n    let s = \"**not bold**\";\n}</code></pre>"));
        assert!(html.contains("<pre><code class=\"language-bash\">echo \"a &amp; b\"</code></pre>"));
        assert!(!html.contains("<b>not bold</b>"));
    }

    #[test]
    fn renders_real_jobs_and_agent_reply_patterns() {
        let md = "✅ **Background job `job-abc12345` completed** (12s)\n\
                  **Task:** Audit [src/telegram.rs](file:///repo/src/telegram.rs#L1-L20)\n\
                  - Fixed `parse_mode` for *streaming* edits\n\
                  - Preserved `foo_bar_baz` and plain snake_case_name";
        let html = markdown_to_telegram_html(md);
        assert_valid_balanced_telegram_html(&html);
        assert!(html.contains("<b>Background job <code>job-abc12345</code> completed</b>"));
        assert!(html.contains("<b>Task:</b> Audit <code>src/telegram.rs</code>"));
        assert!(html.contains("• Fixed <code>parse_mode</code> for <i>streaming</i> edits"));
        assert!(html.contains("• Preserved <code>foo_bar_baz</code> and plain snake_case_name"));
    }

    #[test]
    fn renders_headings_bullets_blockquotes_and_horizontal_rules() {
        let md = "# Top Title\n## **Nested Bold Heading**\n### Section `code`\n- First **item**\n* Second _item_\n  - Nested item\n---\n> Quote line 1 with **bold**\n> Quote line 2 with `code`";
        let html = markdown_to_telegram_html(md);
        assert_valid_balanced_telegram_html(&html);
        assert!(html.contains("<b>Top Title</b>"));
        assert!(html.contains("<b>Nested Bold Heading</b>"));
        assert!(!html.contains("<b><b>"));
        assert!(html.contains("<b>Section <code>code</code></b>"));
        assert!(html.contains("• First <b>item</b>"));
        assert!(html.contains("• Second <i>item</i>"));
        assert!(html.contains("  • Nested item"));
        assert!(html.contains("──────────"));
        assert!(html.contains("<blockquote>Quote line 1 with <b>bold</b>\nQuote line 2 with <code>code</code></blockquote>"));
    }

    #[test]
    fn renders_http_tg_links_and_sanitizes_file_and_javascript_links() {
        let md = concat!(
            "Docs: [Rust (lang)](https://en.wikipedia.org/wiki/Rust_(programming_language)) ",
            "and [Bot](tg://resolve?domain=BotFather&ref=1) ",
            "and [src/telegram.rs](file:///workspace/src/telegram.rs#L10-L20) ",
            "and [`Cargo.toml`](file:///workspace/Cargo.toml) ",
            "and [xss](javascript:alert(1))."
        );
        let html = markdown_to_telegram_html(md);
        assert_valid_balanced_telegram_html(&html);
        assert!(html.contains("<a href=\"https://en.wikipedia.org/wiki/Rust_(programming_language)\">Rust (lang)</a>"));
        assert!(html.contains("<a href=\"tg://resolve?domain=BotFather&amp;ref=1\">Bot</a>"));
        assert!(html.contains("<code>src/telegram.rs</code>"));
        assert!(html.contains("<code>Cargo.toml</code>"));
        assert!(!html.contains("<code><code>"));
        assert!(!html.contains("file://"));
        assert!(!html.contains("javascript:"));
        assert!(html.contains("and xss."));
    }

    #[test]
    fn handles_unclosed_code_fence_and_unclosed_markers_mid_stream() {
        let md = "Working on **partial bold and `unclosed\n```python\ndef compute(x):\n    return x < 10 & y > 2";
        let html = markdown_to_telegram_html(md);
        assert_valid_balanced_telegram_html(&html);
        assert!(html.contains("<pre><code class=\"language-python\">def compute(x):\n    return x &lt; 10 &amp; y &gt; 2</code></pre>"));

        // Streaming cursor appended right after a closing fence must not break the closing fence!
        let completed_fence = "Done:\n```rust\nlet x = 1;\n```";
        let preview = truncate_streaming_preview(completed_fence, 4096);
        let preview_html = markdown_to_telegram_html(&preview);
        assert_valid_balanced_telegram_html(&preview_html);
        assert!(preview_html.contains("<pre><code class=\"language-rust\">let x = 1;</code></pre>\n▍"));

        // Dense HTML chars in streaming preview still fit within 4096 HTML chars.
        let dense = "<a&b> ".repeat(1500);
        let dense_preview = truncate_streaming_preview(&dense, 4096);
        let dense_html = markdown_to_telegram_html(&dense_preview);
        assert_valid_balanced_telegram_html(&dense_html);
        assert!(dense_html.chars().count() <= 4096);
    }

    #[test]
    fn multi_chunk_splitting_preserves_balanced_html_and_fences_across_4096_limit() {
        let mut long_md = String::from("# Big Report\n\n```rust\n");
        for i in 0..220 {
            long_md.push_str(&format!(
                "let item_{i}: Option<Vec<String>> = compute_val({i}) /* a < b && c > d */;\n"
            ));
        }
        long_md.push_str("```\n\n## Summary\n- All **checks** passed for `foo_bar_baz`.\n");

        let chunks = split_markdown_for_telegram_html(&long_md, 4096);
        assert!(
            chunks.len() >= 4,
            "expected multiple chunks for dense code report, got {}",
            chunks.len()
        );
        for (idx, chunk) in chunks.iter().enumerate() {
            let html = markdown_to_telegram_html(chunk);
            assert!(
                html.chars().count() <= 4096,
                "chunk {idx} HTML length {} exceeded 4096",
                html.chars().count()
            );
            assert_valid_balanced_telegram_html(&html);
        }
        let last_html = markdown_to_telegram_html(chunks.last().unwrap());
        assert!(
            last_html.contains("<b>Summary</b>"),
            "code fence leaked into trailing markdown: {last_html}"
        );
        assert!(last_html.contains("<b>checks</b>"));
        assert!(last_html.contains("<code>foo_bar_baz</code>"));
    }
}
