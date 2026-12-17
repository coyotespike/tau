//! Pure-Rust 2× Retina OLED dark-mode PNG card renderer for `/usage`, `tau usage --png`,
//! and `GET /usage.png`.

use std::str::FromStr;
use std::sync::OnceLock;

use anyhow::{anyhow, Context, Result};
use chrono::{DateTime, FixedOffset, NaiveDateTime, TimeZone, Utc};
use chrono_tz::Tz;
use fontdue::{Font, FontSettings};
use tiny_skia::{
    Color, FillRule, GradientStop, LinearGradient, Paint, Path, PathBuilder, Pixmap, Point, Shader,
    SpreadMode, Stroke, Transform,
};

use crate::usage::{CooldownInfo, QuotaBucket, UsageReport};

const FONT_MEDIUM_BYTES: &[u8] = include_bytes!("../assets/fonts/Inter-Medium.ttf");
const FONT_BOLD_BYTES: &[u8] = include_bytes!("../assets/fonts/Inter-Bold.ttf");

// 2× Retina coordinate space (logical points × SCALE = physical pixels)
const SCALE: f32 = 2.0;
const CANVAS_W_PT: f32 = 480.0; // 960 px
const OUTER_PAD_PT: f32 = 20.0; // 40 px
const CARD_W_PT: f32 = CANVAS_W_PT - OUTER_PAD_PT * 2.0; // 440 pt (880 px)
const CARD_GAP_PT: f32 = 12.0;
const CARD_PAD_PT: f32 = 16.0;
const INNER_W_PT: f32 = CARD_W_PT - CARD_PAD_PT * 2.0; // 408 pt (816 px)
const CARD_RADIUS_PT: f32 = 16.0;

const HEADER_H_PT: f32 = 30.0;
const HEADER_BOTTOM_GAP_PT: f32 = 16.0;

const PROVIDER_HEADER_H_PT: f32 = 22.0;
const PROVIDER_DIVIDER_TOP_PT: f32 = 12.0;
const PROVIDER_DIVIDER_BOTTOM_PT: f32 = 14.0;

const BUCKET_ROW1_H_PT: f32 = 18.0;
const BUCKET_ROW1_TO_BAR_PT: f32 = 8.0;
const BUCKET_BAR_H_PT: f32 = 10.0;
const BUCKET_BAR_TO_ROW3_PT: f32 = 7.0;
const BUCKET_ROW3_H_PT: f32 = 13.0;
const BUCKET_BLOCK_H_PT: f32 = BUCKET_ROW1_H_PT
    + BUCKET_ROW1_TO_BAR_PT
    + BUCKET_BAR_H_PT
    + BUCKET_BAR_TO_ROW3_PT
    + BUCKET_ROW3_H_PT; // 56 pt
const BUCKET_GAP_PT: f32 = 16.0;

const EMPTY_COOLDOWN_H_PT: f32 = 40.0;
const COOLDOWN_CARD_PAD_V_PT: f32 = 14.0;
const COOLDOWN_HEADER_H_PT: f32 = 22.0;
const COOLDOWN_HEADER_GAP_PT: f32 = 10.0;
const COOLDOWN_ROW_H_PT: f32 = 34.0;
const COOLDOWN_ROW_GAP_PT: f32 = 8.0;

const NOTES_PAD_V_PT: f32 = 12.0;
const NOTES_HEADER_H_PT: f32 = 16.0;
const NOTES_HEADER_GAP_PT: f32 = 6.0;
const NOTES_LINE_H_PT: f32 = 15.5;
const NOTES_ITEM_GAP_PT: f32 = 4.0;

const KAPPA: f32 = 0.552_284_8;

// Palette
#[derive(Clone, Copy)]
struct Rgba(u8, u8, u8, u8);

impl Rgba {
    const fn rgb(r: u8, g: u8, b: u8) -> Self {
        Self(r, g, b, 255)
    }

    fn to_skia(self) -> Color {
        Color::from_rgba8(self.0, self.1, self.2, self.3)
    }
}

const COL_BG: Rgba = Rgba::rgb(0x0B, 0x0C, 0x10);
const COL_CARD_BG: Rgba = Rgba::rgb(0x14, 0x16, 0x1D);
const COL_CARD_BORDER: Rgba = Rgba::rgb(0x23, 0x27, 0x33);
const COL_DIVIDER: Rgba = Rgba::rgb(0x1F, 0x23, 0x30);
const COL_TRACK_BG: Rgba = Rgba::rgb(0x22, 0x26, 0x33);
const COL_HUB_PILL_BG: Rgba = Rgba::rgb(0x22, 0x26, 0x33);
const COL_HUB_PILL_BORDER: Rgba = Rgba::rgb(0x2E, 0x33, 0x45);
const COL_HUB_PILL_TEXT: Rgba = Rgba::rgb(0x94, 0xA3, 0xB8);

const COL_TEXT_PRIMARY: Rgba = Rgba::rgb(0xF5, 0xF7, 0xFA);
const COL_TEXT_LABEL: Rgba = Rgba::rgb(0xD1, 0xD5, 0xDB);
const COL_TEXT_SECONDARY: Rgba = Rgba::rgb(0x9C, 0xA3, 0xAF);
const COL_TEXT_MUTED: Rgba = Rgba::rgb(0x6B, 0x72, 0x80);

// Provider dots
const COL_DOT_GEMINI: Rgba = Rgba::rgb(0x63, 0x66, 0xF1);
const COL_DOT_CLAUDE_GPT: Rgba = Rgba::rgb(0xF9, 0x73, 0x16);
const COL_DOT_DEFAULT: Rgba = Rgba::rgb(0x22, 0xC5, 0x5E);

// Cooldowns
const COL_READY_BG: Rgba = Rgba::rgb(0x10, 0x1E, 0x19);
const COL_READY_BORDER: Rgba = Rgba::rgb(0x1F, 0x44, 0x35);
const COL_READY_DOT: Rgba = Rgba::rgb(0x22, 0xC5, 0x5E);
const COL_READY_TITLE: Rgba = Rgba::rgb(0xA7, 0xF3, 0xD0);
const COL_READY_SUB: Rgba = Rgba::rgb(0x6E, 0xE7, 0xB7);

const COL_CD_CARD_BORDER: Rgba = Rgba::rgb(0x3D, 0x1E, 0x26);
const COL_CD_ROW_BG: Rgba = Rgba::rgb(0x1F, 0x14, 0x18);
const COL_CD_ROW_BORDER: Rgba = Rgba::rgb(0x52, 0x23, 0x2D);
const COL_CD_DOT: Rgba = Rgba::rgb(0xEF, 0x44, 0x44);
const COL_CD_BACKEND: Rgba = Rgba::rgb(0xFC, 0xA5, 0xA5);
const COL_CD_DUR: Rgba = Rgba::rgb(0xF8, 0x71, 0x71);

struct FontPair {
    medium: Font,
    bold: Font,
}

static FONTS: OnceLock<Result<FontPair, String>> = OnceLock::new();

fn load_fonts() -> Result<&'static FontPair> {
    let res = FONTS.get_or_init(|| {
        let medium = Font::from_bytes(FONT_MEDIUM_BYTES, FontSettings::default())
            .map_err(|e| format!("failed to parse Inter-Medium.ttf: {e}"))?;
        let bold = Font::from_bytes(FONT_BOLD_BYTES, FontSettings::default())
            .map_err(|e| format!("failed to parse Inter-Bold.ttf: {e}"))?;
        Ok(FontPair { medium, bold })
    });
    match res {
        Ok(pair) => Ok(pair),
        Err(msg) => Err(anyhow!("{msg}")),
    }
}

#[derive(Clone, Copy)]
struct ThresholdStyle {
    status_label: &'static str,
    grad_start: Rgba,
    grad_end: Rgba,
    metric_text: Rgba,
    pill_bg: Rgba,
    pill_border: Rgba,
    pill_text: Rgba,
}

fn threshold_style(used_pct: u8) -> ThresholdStyle {
    match used_pct {
        0..=59 => ThresholdStyle {
            status_label: "Healthy",
            grad_start: Rgba::rgb(0x22, 0xC5, 0x5E),
            grad_end: Rgba::rgb(0x34, 0xD3, 0x99),
            metric_text: Rgba::rgb(0x34, 0xD3, 0x99),
            pill_bg: Rgba::rgb(0x11, 0x29, 0x20),
            pill_border: Rgba::rgb(0x1E, 0x4D, 0x3B),
            pill_text: Rgba::rgb(0x34, 0xD3, 0x99),
        },
        60..=79 => ThresholdStyle {
            status_label: "Watch",
            grad_start: Rgba::rgb(0xF5, 0x9E, 0x0B),
            grad_end: Rgba::rgb(0xFB, 0xBF, 0x24),
            metric_text: Rgba::rgb(0xFB, 0xBF, 0x24),
            pill_bg: Rgba::rgb(0x2D, 0x22, 0x12),
            pill_border: Rgba::rgb(0x54, 0x3E, 0x1A),
            pill_text: Rgba::rgb(0xFB, 0xBF, 0x24),
        },
        80..=94 => ThresholdStyle {
            status_label: "Near Limit",
            grad_start: Rgba::rgb(0xF9, 0x73, 0x16),
            grad_end: Rgba::rgb(0xFB, 0x92, 0x3C),
            metric_text: Rgba::rgb(0xFB, 0x92, 0x3C),
            pill_bg: Rgba::rgb(0x2F, 0x1B, 0x12),
            pill_border: Rgba::rgb(0x5A, 0x31, 0x1D),
            pill_text: Rgba::rgb(0xFB, 0x92, 0x3C),
        },
        _ => ThresholdStyle {
            status_label: "Limit Hit",
            grad_start: Rgba::rgb(0xEF, 0x44, 0x44),
            grad_end: Rgba::rgb(0xF8, 0x71, 0x71),
            metric_text: Rgba::rgb(0xF8, 0x71, 0x71),
            pill_bg: Rgba::rgb(0x2F, 0x14, 0x18),
            pill_border: Rgba::rgb(0x5C, 0x23, 0x2B),
            pill_text: Rgba::rgb(0xF8, 0x71, 0x71),
        },
    }
}

fn provider_dot_color(provider: &str) -> Rgba {
    let lower = provider.to_ascii_lowercase();
    if lower.contains("gemini") {
        COL_DOT_GEMINI
    } else if lower.contains("claude")
        || lower.contains("gpt")
        || lower.contains("openai")
        || lower.contains("anthropic")
    {
        COL_DOT_CLAUDE_GPT
    } else {
        COL_DOT_DEFAULT
    }
}

/// Render a [`UsageReport`] as a 2× Retina (`960 px` wide, dynamic height) OLED dark-mode PNG.
pub fn render_usage_card_png(report: &UsageReport) -> Result<Vec<u8>> {
    let fonts = load_fonts()?;

    // Group buckets by provider preserving first-seen order.
    let mut provider_groups: Vec<(&str, Vec<&QuotaBucket>)> = Vec::new();
    for bucket in &report.buckets {
        if let Some((_, list)) = provider_groups
            .iter_mut()
            .find(|(p, _)| *p == bucket.provider.as_str())
        {
            list.push(bucket);
        } else {
            provider_groups.push((bucket.provider.as_str(), vec![bucket]));
        }
    }

    // Pre-wrap notes so height calculation is exact.
    let wrapped_notes: Vec<Vec<String>> = report
        .notes
        .iter()
        .map(|n| wrap_text(&fonts.medium, n, 11.0, INNER_W_PT - 12.0))
        .collect();

    // Compute exact dynamic height in logical points.
    let mut total_h_pt = OUTER_PAD_PT + HEADER_H_PT + HEADER_BOTTOM_GAP_PT;

    if provider_groups.is_empty() {
        total_h_pt += 52.0 + CARD_GAP_PT;
    } else {
        for (_, buckets) in &provider_groups {
            let card_h = provider_card_height(buckets.len());
            total_h_pt += card_h + CARD_GAP_PT;
        }
    }

    let cooldown_card_h = cooldown_card_height(&report.cooldowns);
    total_h_pt += cooldown_card_h;

    let notes_card_h = if wrapped_notes.is_empty() {
        0.0
    } else {
        total_h_pt += CARD_GAP_PT;
        let h = notes_card_height(&wrapped_notes);
        total_h_pt += h;
        h
    };

    total_h_pt += OUTER_PAD_PT;

    let width_px = (CANVAS_W_PT * SCALE).round() as u32;
    let height_px = (total_h_pt * SCALE).ceil() as u32;
    let mut pixmap = Pixmap::new(width_px, height_px)
        .ok_or_else(|| anyhow!("invalid usage card dimensions {width_px}x{height_px}"))?;
    pixmap.fill(COL_BG.to_skia());

    let mut y = OUTER_PAD_PT;

    // 1. Header
    draw_header(&mut pixmap, fonts, report, y);
    y += HEADER_H_PT + HEADER_BOTTOM_GAP_PT;

    // 2. Provider cards
    if provider_groups.is_empty() {
        let empty_h = 52.0;
        draw_card_container(
            &mut pixmap,
            OUTER_PAD_PT,
            y,
            CARD_W_PT,
            empty_h,
            CARD_RADIUS_PT,
            COL_CARD_BG,
            COL_CARD_BORDER,
        );
        let baseline = center_baseline(&fonts.medium, 12.5, y + empty_h * 0.5);
        draw_text(
            &mut pixmap,
            &fonts.medium,
            "No quota buckets reported",
            OUTER_PAD_PT + CARD_PAD_PT,
            baseline,
            12.5,
            COL_TEXT_SECONDARY,
        );
        y += empty_h + CARD_GAP_PT;
    } else {
        for (provider, buckets) in &provider_groups {
            let card_h = provider_card_height(buckets.len());
            draw_provider_card(
                &mut pixmap,
                fonts,
                provider,
                buckets,
                report.collected_at_unix,
                y,
                card_h,
            );
            y += card_h + CARD_GAP_PT;
        }
    }

    // 3. Active Cooldowns footer card
    draw_cooldowns_card(
        &mut pixmap,
        fonts,
        &report.cooldowns,
        report.collected_at_unix,
        y,
        cooldown_card_h,
    );
    y += cooldown_card_h;

    // 4. Optional Notes card
    if !wrapped_notes.is_empty() {
        y += CARD_GAP_PT;
        draw_notes_card(&mut pixmap, fonts, &wrapped_notes, y, notes_card_h);
    }

    pixmap
        .encode_png()
        .context("failed to encode usage card PNG")
}

fn provider_card_height(bucket_count: usize) -> f32 {
    let buckets_h = if bucket_count == 0 {
        0.0
    } else {
        bucket_count as f32 * BUCKET_BLOCK_H_PT
            + (bucket_count.saturating_sub(1)) as f32 * BUCKET_GAP_PT
    };
    CARD_PAD_PT
        + PROVIDER_HEADER_H_PT
        + PROVIDER_DIVIDER_TOP_PT
        + PROVIDER_DIVIDER_BOTTOM_PT
        + buckets_h
        + CARD_PAD_PT
}

fn cooldown_card_height(cooldowns: &[CooldownInfo]) -> f32 {
    if cooldowns.is_empty() {
        EMPTY_COOLDOWN_H_PT
    } else {
        let rows_h = cooldowns.len() as f32 * COOLDOWN_ROW_H_PT
            + (cooldowns.len().saturating_sub(1)) as f32 * COOLDOWN_ROW_GAP_PT;
        COOLDOWN_CARD_PAD_V_PT
            + COOLDOWN_HEADER_H_PT
            + COOLDOWN_HEADER_GAP_PT
            + rows_h
            + COOLDOWN_CARD_PAD_V_PT
    }
}

fn notes_card_height(wrapped_notes: &[Vec<String>]) -> f32 {
    let total_lines: usize = wrapped_notes.iter().map(|lines| lines.len().max(1)).sum();
    let item_gaps = wrapped_notes.len().saturating_sub(1) as f32 * NOTES_ITEM_GAP_PT;
    NOTES_PAD_V_PT
        + NOTES_HEADER_H_PT
        + NOTES_HEADER_GAP_PT
        + total_lines as f32 * NOTES_LINE_H_PT
        + item_gaps
        + NOTES_PAD_V_PT
}

fn draw_header(pixmap: &mut Pixmap, fonts: &FontPair, report: &UsageReport, y: f32) {
    let cy = y + HEADER_H_PT * 0.5;
    let title = "Usage & Quotas";
    let title_size = 22.0;
    let title_x = OUTER_PAD_PT;
    let title_baseline = center_baseline(&fonts.bold, title_size, cy);
    draw_text(
        pixmap,
        &fonts.bold,
        title,
        title_x,
        title_baseline,
        title_size,
        COL_TEXT_PRIMARY,
    );
    let title_w = measure_text(&fonts.bold, title, title_size);

    // Right-aligned timestamp
    let updated_text = format_updated_utc(report.collected_at_unix);
    let updated_size = 11.5;
    let updated_w = measure_text(&fonts.medium, &updated_text, updated_size);
    let updated_x = CANVAS_W_PT - OUTER_PAD_PT - updated_w;
    let updated_baseline = center_baseline(&fonts.medium, updated_size, cy + 1.0);
    draw_text(
        pixmap,
        &fonts.medium,
        &updated_text,
        updated_x,
        updated_baseline,
        updated_size,
        COL_TEXT_MUTED,
    );

    // Optional hub name pill between title and timestamp
    let hub = report.hub.trim();
    if !hub.is_empty() {
        let pill_x = title_x + title_w + 10.0;
        let max_pill_w = (updated_x - 10.0) - pill_x;
        if max_pill_w >= 32.0 {
            let pill_font_size = 11.0;
            let pill_pad_x = 9.0;
            let label = truncate_text(&fonts.medium, hub, pill_font_size, max_pill_w - pill_pad_x * 2.0);
            let label_w = measure_text(&fonts.medium, &label, pill_font_size);
            let pill_w = (label_w + pill_pad_x * 2.0).min(max_pill_w);
            let pill_h = 22.0;
            let pill_y = cy - pill_h * 0.5;
            draw_pill(
                pixmap,
                &fonts.medium,
                &label,
                pill_x,
                pill_y,
                pill_w,
                pill_h,
                pill_font_size,
                COL_HUB_PILL_BG,
                COL_HUB_PILL_BORDER,
                COL_HUB_PILL_TEXT,
            );
        }
    }
}

fn draw_provider_card(
    pixmap: &mut Pixmap,
    fonts: &FontPair,
    provider: &str,
    buckets: &[&QuotaBucket],
    collected_at_unix: i64,
    y: f32,
    card_h: f32,
) {
    draw_card_container(
        pixmap,
        OUTER_PAD_PT,
        y,
        CARD_W_PT,
        card_h,
        CARD_RADIUS_PT,
        COL_CARD_BG,
        COL_CARD_BORDER,
    );

    let inner_x = OUTER_PAD_PT + CARD_PAD_PT;
    let inner_right = OUTER_PAD_PT + CARD_W_PT - CARD_PAD_PT;
    let header_cy = y + CARD_PAD_PT + PROVIDER_HEADER_H_PT * 0.5;

    // Worst bucket determines provider status pill
    let max_used = buckets.iter().map(|b| b.used_pct()).max().unwrap_or(0);
    let status_style = threshold_style(max_used);

    // Status pill on the right
    let pill_font_size = 10.5;
    let pill_pad_x = 9.5;
    let pill_text_w = measure_text(&fonts.bold, status_style.status_label, pill_font_size);
    let pill_w = pill_text_w + pill_pad_x * 2.0;
    let pill_h = 22.0;
    let pill_x = inner_right - pill_w;
    let pill_y = header_cy - pill_h * 0.5;
    draw_pill(
        pixmap,
        &fonts.bold,
        status_style.status_label,
        pill_x,
        pill_y,
        pill_w,
        pill_h,
        pill_font_size,
        status_style.pill_bg,
        status_style.pill_border,
        status_style.pill_text,
    );

    // Provider accent dot (8 pt diameter)
    let dot_r = 4.0;
    draw_circle(
        pixmap,
        inner_x + dot_r,
        header_cy,
        dot_r,
        provider_dot_color(provider),
    );

    // Provider title
    let title_x = inner_x + dot_r * 2.0 + 9.0;
    let max_title_w = (pill_x - 10.0 - title_x).max(40.0);
    let title_size = 15.0;
    let title_text = truncate_text(&fonts.bold, provider, title_size, max_title_w);
    let title_baseline = center_baseline(&fonts.bold, title_size, header_cy);
    draw_text(
        pixmap,
        &fonts.bold,
        &title_text,
        title_x,
        title_baseline,
        title_size,
        COL_TEXT_PRIMARY,
    );

    // Hairline divider
    let divider_y = y + CARD_PAD_PT + PROVIDER_HEADER_H_PT + PROVIDER_DIVIDER_TOP_PT;
    draw_hline(pixmap, inner_x, divider_y, INNER_W_PT, 0.5, COL_DIVIDER);

    // Quota buckets
    let mut by = divider_y + PROVIDER_DIVIDER_BOTTOM_PT;
    for (idx, bucket) in buckets.iter().enumerate() {
        draw_bucket_row(
            pixmap,
            fonts,
            bucket,
            collected_at_unix,
            inner_x,
            by,
            INNER_W_PT,
        );
        by += BUCKET_BLOCK_H_PT;
        if idx + 1 < buckets.len() {
            by += BUCKET_GAP_PT;
        }
    }
}

fn draw_bucket_row(
    pixmap: &mut Pixmap,
    fonts: &FontPair,
    bucket: &QuotaBucket,
    collected_at_unix: i64,
    x: f32,
    y: f32,
    width: f32,
) {
    let used = bucket.used_pct();
    let remaining = 100u8.saturating_sub(used);
    let style = threshold_style(used);

    // Row 1: cleaned window label (left) + "{used}% used · {remaining}% left" (right)
    let row1_cy = y + BUCKET_ROW1_H_PT * 0.5;
    let metric_size = 14.0;
    let sub_size = 12.0;
    let label_size = 12.5;

    let used_str = format!("{used}% used");
    let left_str = format!(" · {remaining}% left");
    let used_w = measure_text(&fonts.bold, &used_str, metric_size);
    let left_w = measure_text(&fonts.medium, &left_str, sub_size);
    let metrics_total_w = used_w + left_w;
    let metrics_x = x + width - metrics_total_w;
    let metrics_baseline = center_baseline(&fonts.bold, metric_size, row1_cy);

    draw_text(
        pixmap,
        &fonts.bold,
        &used_str,
        metrics_x,
        metrics_baseline,
        metric_size,
        style.metric_text,
    );
    draw_text(
        pixmap,
        &fonts.medium,
        &left_str,
        metrics_x + used_w,
        metrics_baseline,
        sub_size,
        COL_TEXT_MUTED,
    );

    let raw_label = clean_window_label(&bucket.window);
    let max_label_w = (metrics_x - 10.0 - x).max(40.0);
    let label = truncate_text(&fonts.medium, raw_label, label_size, max_label_w);
    draw_text(
        pixmap,
        &fonts.medium,
        &label,
        x,
        metrics_baseline,
        label_size,
        COL_TEXT_LABEL,
    );

    // Row 2: 10 pt smooth rounded horizontal pill bar with gradient fill
    let bar_y = y + BUCKET_ROW1_H_PT + BUCKET_ROW1_TO_BAR_PT;
    let bar_r = BUCKET_BAR_H_PT * 0.5;
    fill_rounded_rect(pixmap, x, bar_y, width, BUCKET_BAR_H_PT, bar_r, COL_TRACK_BG);

    if used > 0 {
        let fill_w = ((used as f32 / 100.0) * width).max(8.0).min(width);
        let fill_r = (fill_w * 0.5).min(bar_r);
        fill_rounded_rect_gradient(
            pixmap,
            x,
            bar_y,
            fill_w,
            BUCKET_BAR_H_PT,
            fill_r,
            style.grad_start,
            style.grad_end,
        );
    }

    // Row 3: relative countdown (left) + compact reset timestamp (right)
    let row3_y = bar_y + BUCKET_BAR_H_PT + BUCKET_BAR_TO_ROW3_PT;
    let row3_cy = row3_y + BUCKET_ROW3_H_PT * 0.5;
    let row3_size = 11.0;
    let row3_baseline = center_baseline(&fonts.medium, row3_size, row3_cy);

    let (countdown_left, compact_right) =
        format_reset_row(&bucket.resets_at, collected_at_unix);

    let right_w = if compact_right.is_empty() {
        0.0
    } else {
        measure_text(&fonts.medium, &compact_right, row3_size)
    };
    if !compact_right.is_empty() {
        draw_text(
            pixmap,
            &fonts.medium,
            &compact_right,
            x + width - right_w,
            row3_baseline,
            row3_size,
            COL_TEXT_MUTED,
        );
    }

    let max_left_w = if right_w > 0.0 {
        (width - right_w - 10.0).max(40.0)
    } else {
        width
    };
    let left_text = truncate_text(&fonts.medium, &countdown_left, row3_size, max_left_w);
    draw_text(
        pixmap,
        &fonts.medium,
        &left_text,
        x,
        row3_baseline,
        row3_size,
        COL_TEXT_SECONDARY,
    );
}

fn draw_cooldowns_card(
    pixmap: &mut Pixmap,
    fonts: &FontPair,
    cooldowns: &[CooldownInfo],
    collected_at_unix: i64,
    y: f32,
    card_h: f32,
) {
    if cooldowns.is_empty() {
        draw_card_container(
            pixmap,
            OUTER_PAD_PT,
            y,
            CARD_W_PT,
            card_h,
            14.0,
            COL_READY_BG,
            COL_READY_BORDER,
        );
        let cy = y + card_h * 0.5;
        let inner_x = OUTER_PAD_PT + CARD_PAD_PT;
        let dot_r = 4.0;
        draw_circle(pixmap, inner_x + dot_r, cy, dot_r, COL_READY_DOT);

        let text_x = inner_x + dot_r * 2.0 + 9.0;
        let font_size = 12.0;
        let baseline = center_baseline(&fonts.bold, font_size, cy);
        let lead = "All backends ready";
        draw_text(
            pixmap,
            &fonts.bold,
            lead,
            text_x,
            baseline,
            font_size,
            COL_READY_TITLE,
        );
        let lead_w = measure_text(&fonts.bold, lead, font_size);
        draw_text(
            pixmap,
            &fonts.medium,
            " · 0 cooldowns",
            text_x + lead_w,
            baseline,
            font_size,
            COL_READY_SUB,
        );
        return;
    }

    draw_card_container(
        pixmap,
        OUTER_PAD_PT,
        y,
        CARD_W_PT,
        card_h,
        CARD_RADIUS_PT,
        COL_CARD_BG,
        COL_CD_CARD_BORDER,
    );

    let inner_x = OUTER_PAD_PT + CARD_PAD_PT;
    let inner_right = OUTER_PAD_PT + CARD_W_PT - CARD_PAD_PT;
    let header_cy = y + COOLDOWN_CARD_PAD_V_PT + COOLDOWN_HEADER_H_PT * 0.5;

    let dot_r = 4.0;
    draw_circle(pixmap, inner_x + dot_r, header_cy, dot_r, COL_CD_DOT);
    let title_baseline = center_baseline(&fonts.bold, 13.5, header_cy);
    draw_text(
        pixmap,
        &fonts.bold,
        "Active Cooldowns",
        inner_x + dot_r * 2.0 + 9.0,
        title_baseline,
        13.5,
        COL_TEXT_PRIMARY,
    );

    let count_label = format!("{} active", cooldowns.len());
    let pill_font_size = 10.5;
    let pill_pad_x = 9.0;
    let pill_w = measure_text(&fonts.bold, &count_label, pill_font_size) + pill_pad_x * 2.0;
    let pill_h = 20.0;
    draw_pill(
        pixmap,
        &fonts.bold,
        &count_label,
        inner_right - pill_w,
        header_cy - pill_h * 0.5,
        pill_w,
        pill_h,
        pill_font_size,
        COL_CD_ROW_BG,
        COL_CD_ROW_BORDER,
        COL_CD_DUR,
    );

    let mut ry = y + COOLDOWN_CARD_PAD_V_PT + COOLDOWN_HEADER_H_PT + COOLDOWN_HEADER_GAP_PT;
    for (idx, cd) in cooldowns.iter().enumerate() {
        draw_card_container(
            pixmap,
            inner_x,
            ry,
            INNER_W_PT,
            COOLDOWN_ROW_H_PT,
            10.0,
            COL_CD_ROW_BG,
            COL_CD_ROW_BORDER,
        );
        let rcy = ry + COOLDOWN_ROW_H_PT * 0.5;
        let pad_x = 12.0;
        let mut cx = inner_x + pad_x;
        let max_x = inner_x + INNER_W_PT - pad_x;

        let font_size = 11.5;
        let baseline = center_baseline(&fonts.bold, font_size, rcy);

        let dur = format_cooldown_remaining((cd.until_unix - collected_at_unix).max(0));
        let dur_seg = format!(" · {dur} left");
        let dur_w = measure_text(&fonts.medium, &dur_seg, font_size);

        let backend_max_w = ((max_x - cx) - dur_w).max(40.0);
        let backend_txt = truncate_text(&fonts.bold, &cd.backend_id, font_size, backend_max_w);
        draw_text(
            pixmap,
            &fonts.bold,
            &backend_txt,
            cx,
            baseline,
            font_size,
            COL_CD_BACKEND,
        );
        cx += measure_text(&fonts.bold, &backend_txt, font_size);

        if cx + dur_w <= max_x + 1.0 {
            draw_text(
                pixmap,
                &fonts.medium,
                &dur_seg,
                cx,
                baseline,
                font_size,
                COL_CD_DUR,
            );
            cx += dur_w;
        }

        let reason = cd.reason.trim();
        if !reason.is_empty() && max_x - cx > 24.0 {
            let reason_seg = format!(" · {reason}");
            let clipped = truncate_text(&fonts.medium, &reason_seg, font_size, max_x - cx);
            draw_text(
                pixmap,
                &fonts.medium,
                &clipped,
                cx,
                baseline,
                font_size,
                COL_TEXT_LABEL,
            );
        }

        ry += COOLDOWN_ROW_H_PT;
        if idx + 1 < cooldowns.len() {
            ry += COOLDOWN_ROW_GAP_PT;
        }
    }
}

fn draw_notes_card(
    pixmap: &mut Pixmap,
    fonts: &FontPair,
    wrapped_notes: &[Vec<String>],
    y: f32,
    card_h: f32,
) {
    draw_card_container(
        pixmap,
        OUTER_PAD_PT,
        y,
        CARD_W_PT,
        card_h,
        14.0,
        COL_CARD_BG,
        COL_CARD_BORDER,
    );

    let inner_x = OUTER_PAD_PT + CARD_PAD_PT;
    let header_cy = y + NOTES_PAD_V_PT + NOTES_HEADER_H_PT * 0.5;
    let header_baseline = center_baseline(&fonts.bold, 11.5, header_cy);
    draw_text(
        pixmap,
        &fonts.bold,
        "Notes",
        inner_x,
        header_baseline,
        11.5,
        COL_TEXT_SECONDARY,
    );

    let mut ly = y + NOTES_PAD_V_PT + NOTES_HEADER_H_PT + NOTES_HEADER_GAP_PT;
    for (note_idx, lines) in wrapped_notes.iter().enumerate() {
        for (line_idx, line) in lines.iter().enumerate() {
            let line_cy = ly + NOTES_LINE_H_PT * 0.5;
            let baseline = center_baseline(&fonts.medium, 11.0, line_cy);
            if line_idx == 0 {
                draw_text(
                    pixmap,
                    &fonts.medium,
                    "•",
                    inner_x,
                    baseline,
                    11.0,
                    COL_TEXT_MUTED,
                );
            }
            draw_text(
                pixmap,
                &fonts.medium,
                line,
                inner_x + 12.0,
                baseline,
                11.0,
                COL_TEXT_MUTED,
            );
            ly += NOTES_LINE_H_PT;
        }
        if note_idx + 1 < wrapped_notes.len() {
            ly += NOTES_ITEM_GAP_PT;
        }
    }
}

// --- Formatting & Timestamp Helpers ---

pub(crate) fn clean_window_label(window: &str) -> &str {
    let trimmed = window.trim();
    if trimmed.is_empty() {
        return "Quota";
    }
    const SUFFIX: &str = " remaining";
    let stripped = if trimmed.len() >= SUFFIX.len() {
        let split_at = trimmed.len() - SUFFIX.len();
        if trimmed.is_char_boundary(split_at)
            && trimmed[split_at..].eq_ignore_ascii_case(SUFFIX)
        {
            trimmed[..split_at].trim_end()
        } else {
            trimmed
        }
    } else {
        trimmed
    };
    if stripped.is_empty() {
        "Quota"
    } else {
        stripped
    }
}

fn format_updated_utc(collected_at_unix: i64) -> String {
    DateTime::from_timestamp(collected_at_unix, 0)
        .map(|dt| format!("Updated {} UTC", dt.format("%H:%M")))
        .unwrap_or_else(|| "Updated --:-- UTC".to_string())
}

fn format_cooldown_remaining(secs: i64) -> String {
    let total = secs.max(0);
    let days = total / 86_400;
    let hours = (total % 86_400) / 3600;
    let mins = (total % 3600) / 60;
    let rem_secs = total % 60;
    if days > 0 {
        if hours > 0 {
            format!("{days}d {hours}h")
        } else {
            format!("{days}d")
        }
    } else if hours > 0 {
        if mins > 0 {
            format!("{hours}h {mins}m")
        } else {
            format!("{hours}h")
        }
    } else if mins > 0 {
        format!("{mins}m")
    } else {
        format!("{rem_secs}s")
    }
}

/// Format the relative countdown (left) and compact reset time (right) for a bucket.
pub(crate) fn format_reset_row(resets_at: &str, collected_at_unix: i64) -> (String, String) {
    let trimmed = resets_at.trim();
    if trimmed.is_empty() {
        return ("Reset time unavailable".to_string(), String::new());
    }

    if let Some((reset_unix, compact)) = parse_resets_at(trimmed) {
        let delta = reset_unix - collected_at_unix;
        let countdown = format_relative_countdown(delta);
        return (countdown, compact);
    }

    (format!("Resets {trimmed}"), String::new())
}

pub(crate) fn format_relative_countdown(delta_secs: i64) -> String {
    if delta_secs <= 0 {
        return "Resetting soon".to_string();
    }
    let days = delta_secs / 86_400;
    let hours = (delta_secs % 86_400) / 3600;
    let mins = (delta_secs % 3600) / 60;

    if days > 0 {
        if hours > 0 {
            format!("Resets in {days}d {hours}h")
        } else {
            format!("Resets in {days}d")
        }
    } else if hours > 0 {
        if mins > 0 {
            format!("Resets in {hours}h {mins}m")
        } else {
            format!("Resets in {hours}h")
        }
    } else if mins > 0 {
        format!("Resets in {mins}m")
    } else {
        "Resets in <1m".to_string()
    }
}

/// Parse `resets_at` in either RFC 3339 (`2026-12-16T19:53:00Z`) or
/// `YYYY-MM-DD HH:MM[:SS] <TZ>` (e.g. `2026-12-20 16:42 CST`), returning
/// `(unix_seconds, compact_display)`.
pub(crate) fn parse_resets_at(raw: &str) -> Option<(i64, String)> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return None;
    }

    // 1. RFC 3339
    if let Ok(dt) = DateTime::parse_from_rfc3339(trimmed) {
        let utc = dt.with_timezone(&Utc);
        let compact = utc.format("%b %-d, %H:%M UTC").to_string();
        return Some((utc.timestamp(), compact));
    }

    // 2. "YYYY-MM-DD HH:MM TZ" or "YYYY-MM-DD HH:MM:SS TZ"
    let parts: Vec<&str> = trimmed.split_whitespace().collect();
    if parts.len() == 3 {
        let date_time_str = format!("{} {}", parts[0], parts[1]);
        let naive = NaiveDateTime::parse_from_str(&date_time_str, "%Y-%m-%d %H:%M:%S")
            .or_else(|_| NaiveDateTime::parse_from_str(&date_time_str, "%Y-%m-%d %H:%M"))
            .ok()?;
        let tz_tok = parts[2];

        // Numeric offset e.g. +08:00, -0600, Z
        if let Some(offset) = parse_numeric_offset(tz_tok) {
            let dt = offset.from_local_datetime(&naive).single()?;
            let compact = format!("{}, {} {}", naive.format("%b %-d"), naive.format("%H:%M"), tz_tok);
            return Some((dt.timestamp(), compact));
        }

        // IANA timezone via chrono-tz (e.g. America/Chicago, UTC)
        if let Ok(tz) = Tz::from_str(tz_tok) {
            let dt = tz
                .from_local_datetime(&naive)
                .earliest()
                .or_else(|| tz.from_local_datetime(&naive).latest())?;
            let compact = format!("{}, {} {}", naive.format("%b %-d"), naive.format("%H:%M"), tz_tok);
            return Some((dt.timestamp(), compact));
        }

        // Common timezone abbreviations
        if let Some(offset) = parse_tz_abbrev(tz_tok) {
            let dt = offset.from_local_datetime(&naive).single()?;
            let compact = format!("{}, {} {}", naive.format("%b %-d"), naive.format("%H:%M"), tz_tok);
            return Some((dt.timestamp(), compact));
        }
    }

    None
}

fn parse_numeric_offset(tok: &str) -> Option<FixedOffset> {
    if tok.eq_ignore_ascii_case("Z") {
        return FixedOffset::east_opt(0);
    }
    let bytes = tok.as_bytes();
    if bytes.len() < 5 {
        return None;
    }
    let sign = match bytes[0] {
        b'+' => 1,
        b'-' => -1,
        _ => return None,
    };
    let rest = &tok[1..];
    let (h_str, m_str) = if let Some((h, m)) = rest.split_once(':') {
        (h, m)
    } else if rest.len() == 4 {
        (&rest[..2], &rest[2..])
    } else {
        return None;
    };
    let hours: i32 = h_str.parse().ok()?;
    let mins: i32 = m_str.parse().ok()?;
    if hours > 23 || mins > 59 {
        return None;
    }
    FixedOffset::east_opt(sign * (hours * 3600 + mins * 60))
}

fn parse_tz_abbrev(tok: &str) -> Option<FixedOffset> {
    let secs = match tok.to_ascii_uppercase().as_str() {
        "UTC" | "GMT" => 0,
        "EST" => -5 * 3600,
        "EDT" => -4 * 3600,
        "CST" => -6 * 3600,
        "CDT" => -5 * 3600,
        "MST" => -7 * 3600,
        "MDT" => -6 * 3600,
        "PST" => -8 * 3600,
        "PDT" => -7 * 3600,
        "AKST" => -9 * 3600,
        "AKDT" => -8 * 3600,
        "HST" => -10 * 3600,
        "BST" | "CET" | "WAT" => 3600,
        "CEST" | "EET" | "SAST" => 2 * 3600,
        "EEST" | "MSK" | "EAT" => 3 * 3600,
        "GST" => 4 * 3600,
        "IST" => 5 * 3600 + 1800,
        "ICT" | "WIB" => 7 * 3600,
        "SGT" | "HKT" | "AWST" | "PHT" | "MYT" => 8 * 3600,
        "JST" | "KST" => 9 * 3600,
        "AEST" => 10 * 3600,
        "AEDT" => 11 * 3600,
        "NZST" => 12 * 3600,
        "NZDT" => 13 * 3600,
        _ => return None,
    };
    FixedOffset::east_opt(secs)
}

// --- Vector & Typography Primitives ---

#[allow(clippy::too_many_arguments)]
fn draw_card_container(
    pixmap: &mut Pixmap,
    x: f32,
    y: f32,
    w: f32,
    h: f32,
    radius: f32,
    fill: Rgba,
    border: Rgba,
) {
    fill_rounded_rect(pixmap, x, y, w, h, radius, fill);
    stroke_rounded_rect(pixmap, x + 0.5, y + 0.5, w - 1.0, h - 1.0, (radius - 0.5).max(0.0), 1.0, border);
}

#[allow(clippy::too_many_arguments)]
fn draw_pill(
    pixmap: &mut Pixmap,
    font: &Font,
    label: &str,
    x: f32,
    y: f32,
    w: f32,
    h: f32,
    font_size: f32,
    bg: Rgba,
    border: Rgba,
    text_color: Rgba,
) {
    let r = h * 0.5;
    draw_card_container(pixmap, x, y, w, h, r, bg, border);
    let tw = measure_text(font, label, font_size);
    let tx = x + (w - tw) * 0.5;
    let baseline = center_baseline(font, font_size, y + h * 0.5);
    draw_text(pixmap, font, label, tx, baseline, font_size, text_color);
}

fn draw_circle(pixmap: &mut Pixmap, cx_pt: f32, cy_pt: f32, r_pt: f32, color: Rgba) {
    let Some(path) = PathBuilder::from_circle(cx_pt * SCALE, cy_pt * SCALE, r_pt * SCALE) else {
        return;
    };
    let mut paint = Paint::default();
    paint.set_color(color.to_skia());
    paint.anti_alias = true;
    pixmap.fill_path(&path, &paint, FillRule::Winding, Transform::identity(), None);
}

fn draw_hline(pixmap: &mut Pixmap, x_pt: f32, y_pt: f32, w_pt: f32, h_pt: f32, color: Rgba) {
    let Some(rect) = tiny_skia::Rect::from_xywh(
        x_pt * SCALE,
        y_pt * SCALE,
        w_pt * SCALE,
        (h_pt * SCALE).max(1.0),
    ) else {
        return;
    };
    let mut paint = Paint::default();
    paint.set_color(color.to_skia());
    paint.anti_alias = false;
    pixmap.fill_rect(rect, &paint, Transform::identity(), None);
}

fn rounded_rect_path(x_pt: f32, y_pt: f32, w_pt: f32, h_pt: f32, r_pt: f32) -> Option<Path> {
    if w_pt <= 0.0 || h_pt <= 0.0 {
        return None;
    }
    let x = x_pt * SCALE;
    let y = y_pt * SCALE;
    let w = w_pt * SCALE;
    let h = h_pt * SCALE;
    let r = (r_pt * SCALE).clamp(0.0, (w * 0.5).min(h * 0.5));
    let k = r * KAPPA;

    let mut pb = PathBuilder::new();
    pb.move_to(x + r, y);
    pb.line_to(x + w - r, y);
    if r > 0.0 {
        pb.cubic_to(x + w - r + k, y, x + w, y + r - k, x + w, y + r);
    }
    pb.line_to(x + w, y + h - r);
    if r > 0.0 {
        pb.cubic_to(x + w, y + h - r + k, x + w - r + k, y + h, x + w - r, y + h);
    }
    pb.line_to(x + r, y + h);
    if r > 0.0 {
        pb.cubic_to(x + r - k, y + h, x, y + h - r + k, x, y + h - r);
    }
    pb.line_to(x, y + r);
    if r > 0.0 {
        pb.cubic_to(x, y + r - k, x + r - k, y, x + r, y);
    }
    pb.close();
    pb.finish()
}

fn fill_rounded_rect(
    pixmap: &mut Pixmap,
    x_pt: f32,
    y_pt: f32,
    w_pt: f32,
    h_pt: f32,
    r_pt: f32,
    color: Rgba,
) {
    let Some(path) = rounded_rect_path(x_pt, y_pt, w_pt, h_pt, r_pt) else {
        return;
    };
    let mut paint = Paint::default();
    paint.set_color(color.to_skia());
    paint.anti_alias = true;
    pixmap.fill_path(&path, &paint, FillRule::Winding, Transform::identity(), None);
}

#[allow(clippy::too_many_arguments)]
fn fill_rounded_rect_gradient(
    pixmap: &mut Pixmap,
    x_pt: f32,
    y_pt: f32,
    w_pt: f32,
    h_pt: f32,
    r_pt: f32,
    start: Rgba,
    end: Rgba,
) {
    let Some(path) = rounded_rect_path(x_pt, y_pt, w_pt, h_pt, r_pt) else {
        return;
    };
    let shader = LinearGradient::new(
        Point::from_xy(x_pt * SCALE, y_pt * SCALE),
        Point::from_xy((x_pt + w_pt) * SCALE, y_pt * SCALE),
        vec![
            GradientStop::new(0.0, start.to_skia()),
            GradientStop::new(1.0, end.to_skia()),
        ],
        SpreadMode::Pad,
        Transform::identity(),
    );
    let paint = Paint {
        shader: shader.unwrap_or_else(|| Shader::SolidColor(start.to_skia())),
        anti_alias: true,
        ..Paint::default()
    };
    pixmap.fill_path(&path, &paint, FillRule::Winding, Transform::identity(), None);
}

#[allow(clippy::too_many_arguments)]
fn stroke_rounded_rect(
    pixmap: &mut Pixmap,
    x_pt: f32,
    y_pt: f32,
    w_pt: f32,
    h_pt: f32,
    r_pt: f32,
    stroke_w_pt: f32,
    color: Rgba,
) {
    let Some(path) = rounded_rect_path(x_pt, y_pt, w_pt, h_pt, r_pt) else {
        return;
    };
    let mut paint = Paint::default();
    paint.set_color(color.to_skia());
    paint.anti_alias = true;
    let stroke = Stroke {
        width: stroke_w_pt * SCALE,
        ..Stroke::default()
    };
    pixmap.stroke_path(&path, &paint, &stroke, Transform::identity(), None);
}

/// Compute the baseline Y (in logical points) that vertically centers cap-height text at `cy_pt`.
fn center_baseline(font: &Font, size_pt: f32, cy_pt: f32) -> f32 {
    let px = size_pt * SCALE;
    let m = font.metrics('H', px);
    let cap_h_pt = if m.height > 0 {
        m.height as f32 / SCALE
    } else {
        size_pt * 0.72
    };
    cy_pt + cap_h_pt * 0.5
}

fn measure_text(font: &Font, text: &str, size_pt: f32) -> f32 {
    let px = size_pt * SCALE;
    let mut width_px = 0.0f32;
    let mut prev: Option<char> = None;
    for ch in text.chars() {
        if let Some(p) = prev {
            if let Some(kern) = font.horizontal_kern(p, ch, px) {
                width_px += kern;
            }
        }
        let m = font.metrics(ch, px);
        width_px += m.advance_width;
        prev = Some(ch);
    }
    width_px / SCALE
}

fn truncate_text(font: &Font, text: &str, size_pt: f32, max_width_pt: f32) -> String {
    if max_width_pt <= 0.0 {
        return String::new();
    }
    if measure_text(font, text, size_pt) <= max_width_pt {
        return text.to_string();
    }
    let ellipsis = "...";
    let ellipsis_w = measure_text(font, ellipsis, size_pt);
    if ellipsis_w >= max_width_pt {
        return String::new();
    }
    let mut out = String::new();
    for ch in text.chars() {
        let mut candidate = out.clone();
        candidate.push(ch);
        if measure_text(font, &candidate, size_pt) + ellipsis_w > max_width_pt {
            break;
        }
        out.push(ch);
    }
    let trimmed = out.trim_end();
    format!("{trimmed}{ellipsis}")
}

fn wrap_text(font: &Font, text: &str, size_pt: f32, max_width_pt: f32) -> Vec<String> {
    let mut lines = Vec::new();
    let mut current = String::new();

    for word in text.split_whitespace() {
        if current.is_empty() {
            if measure_text(font, word, size_pt) <= max_width_pt {
                current.push_str(word);
            } else {
                current.push_str(&truncate_text(font, word, size_pt, max_width_pt));
            }
        } else {
            let candidate = format!("{current} {word}");
            if measure_text(font, &candidate, size_pt) <= max_width_pt {
                current = candidate;
            } else {
                lines.push(current);
                current = if measure_text(font, word, size_pt) <= max_width_pt {
                    word.to_string()
                } else {
                    truncate_text(font, word, size_pt, max_width_pt)
                };
            }
        }
    }

    if !current.is_empty() {
        lines.push(current);
    }
    if lines.is_empty() {
        lines.push(String::new());
    }
    lines
}

fn draw_text(
    pixmap: &mut Pixmap,
    font: &Font,
    text: &str,
    x_pt: f32,
    baseline_y_pt: f32,
    size_pt: f32,
    color: Rgba,
) {
    let px = size_pt * SCALE;
    let mut cursor_x = x_pt * SCALE;
    let baseline_y = baseline_y_pt * SCALE;
    let img_w = pixmap.width() as i32;
    let img_h = pixmap.height() as i32;
    let data = pixmap.data_mut();

    let mut prev: Option<char> = None;
    for ch in text.chars() {
        if let Some(p) = prev {
            if let Some(kern) = font.horizontal_kern(p, ch, px) {
                cursor_x += kern;
            }
        }

        let (metrics, bitmap) = font.rasterize(ch, px);
        if metrics.width > 0 && metrics.height > 0 {
            let gx0 = (cursor_x + metrics.xmin as f32).round() as i32;
            let gy0 = (baseline_y - (metrics.ymin as f32 + metrics.height as f32)).round() as i32;

            for row in 0..metrics.height {
                let py = gy0 + row as i32;
                if py < 0 || py >= img_h {
                    continue;
                }
                let row_off = row * metrics.width;
                let dst_row_off = (py as usize) * (img_w as usize) * 4;
                for col in 0..metrics.width {
                    let cov = bitmap[row_off + col];
                    if cov == 0 {
                        continue;
                    }
                    let px_i = gx0 + col as i32;
                    if px_i < 0 || px_i >= img_w {
                        continue;
                    }
                    let idx = dst_row_off + (px_i as usize) * 4;
                    blend_premultiplied_pixel(
                        &mut data[idx..idx + 4],
                        color.0,
                        color.1,
                        color.2,
                        color.3,
                        cov,
                    );
                }
            }
        }

        cursor_x += metrics.advance_width;
        prev = Some(ch);
    }
}

#[inline]
fn blend_premultiplied_pixel(dst: &mut [u8], r: u8, g: u8, b: u8, a: u8, cov: u8) {
    let src_a = ((cov as u32) * (a as u32) + 127) / 255;
    if src_a == 0 {
        return;
    }
    let inv_a = 255 - src_a;
    let src_r = ((r as u32) * src_a + 127) / 255;
    let src_g = ((g as u32) * src_a + 127) / 255;
    let src_b = ((b as u32) * src_a + 127) / 255;

    dst[0] = (src_r + ((dst[0] as u32) * inv_a + 127) / 255).min(255) as u8;
    dst[1] = (src_g + ((dst[1] as u32) * inv_a + 127) / 255).min(255) as u8;
    dst[2] = (src_b + ((dst[2] as u32) * inv_a + 127) / 255).min(255) as u8;
    dst[3] = (src_a + ((dst[3] as u32) * inv_a + 127) / 255).min(255) as u8;
}

#[cfg(test)]
mod tests {
    use super::*;

    const PNG_SIG: &[u8; 8] = b"\x89PNG\r\n\x1a\n";

    fn sample_report() -> UsageReport {
        UsageReport {
            hub: "demo-hub".to_string(),
            collected_at_unix: 1_797_446_400, // 2026-12-16 18:40 UTC
            buckets: vec![
                QuotaBucket {
                    provider: "Gemini Models".to_string(),
                    window: "Five Hour Limit Remaining".to_string(),
                    remaining_pct: 79,
                    resets_at: "2026-12-16 13:53 CST".to_string(),
                },
                QuotaBucket {
                    provider: "Gemini Models".to_string(),
                    window: "Weekly Limit Remaining".to_string(),
                    remaining_pct: 95,
                    resets_at: "2026-12-20 16:42 CST".to_string(),
                },
                QuotaBucket {
                    provider: "Claude and GPT models".to_string(),
                    window: "Five Hour Limit Remaining".to_string(),
                    remaining_pct: 32,
                    resets_at: "2026-12-16T22:15:00Z".to_string(),
                },
                QuotaBucket {
                    provider: "Claude and GPT models".to_string(),
                    window: "Weekly Limit Remaining".to_string(),
                    remaining_pct: 12,
                    resets_at: "2026-12-23 10:28 CST".to_string(),
                },
            ],
            cooldowns: vec![],
            notes: vec![],
        }
    }

    fn png_dimensions(bytes: &[u8]) -> (u32, u32) {
        assert!(bytes.len() > 24);
        assert_eq!(&bytes[..8], PNG_SIG);
        assert_eq!(&bytes[12..16], b"IHDR");
        let w = u32::from_be_bytes(bytes[16..20].try_into().unwrap());
        let h = u32::from_be_bytes(bytes[20..24].try_into().unwrap());
        (w, h)
    }

    #[test]
    fn embedded_fonts_have_required_glyphs() {
        let fonts = load_fonts().expect("fonts should load");
        for ch in ['A', 'z', '0', '9', '%', '·', '•', '-', ':'] {
            assert!(
                fonts.medium.lookup_glyph_index(ch) != 0,
                "Inter-Medium missing glyph for '{ch}'"
            );
            assert!(
                fonts.bold.lookup_glyph_index(ch) != 0,
                "Inter-Bold missing glyph for '{ch}'"
            );
        }
    }

    #[test]
    fn renders_valid_retina_png_for_standard_report() {
        let report = sample_report();
        let png = render_usage_card_png(&report).expect("render should succeed");
        let (w, h) = png_dimensions(&png);
        assert_eq!(w, 960);
        assert!(h > 400, "unexpectedly small height {h}");
        assert!(png.len() > 5_000, "PNG unexpectedly tiny: {} bytes", png.len());
    }

    #[test]
    fn renders_empty_buckets_gracefully() {
        let report = UsageReport {
            hub: "empty-hub".to_string(),
            collected_at_unix: 1_797_446_400,
            buckets: vec![],
            cooldowns: vec![],
            notes: vec!["No ACP agy backend configured; skipped CLI quota probe.".to_string()],
        };
        let png = render_usage_card_png(&report).expect("empty report should render");
        let (w, h) = png_dimensions(&png);
        assert_eq!(w, 960);
        assert!(h > 200);
    }

    #[test]
    fn renders_active_cooldowns_and_exhausted_thresholds() {
        let report = UsageReport {
            hub: "prod-hub".to_string(),
            collected_at_unix: 1_797_446_400,
            buckets: vec![
                QuotaBucket {
                    provider: "Gemini Models".to_string(),
                    window: "Five Hour Limit Remaining".to_string(),
                    remaining_pct: 100, // 0% used
                    resets_at: "2026-12-16 17:31 CST".to_string(),
                },
                QuotaBucket {
                    provider: "Claude and GPT models".to_string(),
                    window: "Five Hour Limit Remaining".to_string(),
                    remaining_pct: 0, // 100% used -> Limit Hit
                    resets_at: "2026-12-16 14:15 CST".to_string(),
                },
                QuotaBucket {
                    provider: "Custom Provider".to_string(),
                    window: "Daily Quota".to_string(),
                    remaining_pct: 99, // 1% used -> minimum 8pt nub
                    resets_at: "tomorrow morning".to_string(), // unparseable fallback
                },
            ],
            cooldowns: vec![
                CooldownInfo {
                    backend_id: "agy_primary".to_string(),
                    until_unix: 1_797_446_400 + 840, // 14m
                    reason: "rate_limited".to_string(),
                },
                CooldownInfo {
                    backend_id: "claude_secondary".to_string(),
                    until_unix: 1_797_446_400 + 3900, // 1h 5m
                    reason: "HTTP 429 quota exceeded on upstream endpoint".to_string(),
                },
            ],
            notes: vec![
                "Secondary backend fallback active during cooldown window.".to_string(),
            ],
        };
        let png = render_usage_card_png(&report).expect("cooldown/exhausted report should render");
        let (w, h) = png_dimensions(&png);
        assert_eq!(w, 960);
        assert!(h > 600);
    }

    #[test]
    fn threshold_styles_cover_all_bands() {
        assert_eq!(threshold_style(0).status_label, "Healthy");
        assert_eq!(threshold_style(59).status_label, "Healthy");
        assert_eq!(threshold_style(60).status_label, "Watch");
        assert_eq!(threshold_style(79).status_label, "Watch");
        assert_eq!(threshold_style(80).status_label, "Near Limit");
        assert_eq!(threshold_style(94).status_label, "Near Limit");
        assert_eq!(threshold_style(95).status_label, "Limit Hit");
        assert_eq!(threshold_style(100).status_label, "Limit Hit");
    }

    #[test]
    fn countdown_and_timestamp_parsing_handles_cst_rfc3339_and_fallback() {
        // collected_at_unix = 2026-12-16 18:40:00 UTC = 2026-12-16 12:40:00 CST (-06:00)
        let now = 1_797_446_400;

        let (left, right) = format_reset_row("2026-12-16 17:31 CST", now);
        assert_eq!(left, "Resets in 4h 51m");
        assert_eq!(right, "Dec 16, 17:31 CST");

        let (left, right) = format_reset_row("2026-12-20 16:42 CST", now);
        assert_eq!(left, "Resets in 4d 4h");
        assert_eq!(right, "Dec 20, 16:42 CST");

        let (left, right) = format_reset_row("2026-12-16T22:15:00Z", now);
        assert_eq!(left, "Resets in 3h 35m");
        assert_eq!(right, "Dec 16, 22:15 UTC");

        let (left, right) = format_reset_row("2026-12-16 12:00 CST", now);
        assert_eq!(left, "Resetting soon");
        assert_eq!(right, "Dec 16, 12:00 CST");

        let (left, right) = format_reset_row("next Monday", now);
        assert_eq!(left, "Resets next Monday");
        assert_eq!(right, "");
    }
}
