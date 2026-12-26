//! Offscreen GPU rasterization of explicit Edgeless canvas elements.
//!
//! Supported on macOS desktop hosts (and headless tests). Non-macOS desktop hosts whose
//! `Window::render_to_image` is unimplemented return `Ok(None)` without panicking.

use std::{cell::Cell, collections::BTreeSet, rc::Rc, sync::Arc};

use blocksuite_playground_doc::read::PageSnapshot;
use image::{ImageEncoder, codecs::png::PngEncoder};
use ui::{
    App, AppContext, Bounds, Context, Entity, Hsla, Pixels, Render, Rgba, Size, Task, Window,
    WindowBackgroundAppearance, WindowBounds, WindowOptions, div, point, prelude::*, px, size,
};

use super::{
    EdgelessCamera, EdgelessCanvasState, EdgelessRenderInput, WorldRect,
    copy_as_image::collect_capture_descendants, prepare_edgeless_scene, render_edgeless_capture,
    rotated_bounds,
};
use crate::{CaptureError, PlaygroundMode, PlaygroundView, full_doc_capture, theme::FONT_SANS};

const MAX_EDGE_PX: u32 = 4096;
const MAX_PADDING_PX: u32 = 128;
const MAX_AREA_PX: u64 = 4_194_304;

#[derive(Clone, Copy, Debug, PartialEq)]
struct RasterGeometry {
    width_px: u32,
    height_px: u32,
    logical_w: f32,
    logical_h: f32,
    camera: EdgelessCamera,
}

fn compute_raster_geometry(
    bounds: WorldRect,
    max_edge_px: u32,
    padding_px: u32,
    window_scale: f32,
) -> Option<RasterGeometry> {
    if max_edge_px == 0
        || !bounds.w.is_finite()
        || !bounds.h.is_finite()
        || bounds.w <= 0.0
        || bounds.h <= 0.0
    {
        return None;
    }
    let max_edge = max_edge_px.min(MAX_EDGE_PX);
    let mut eff_pad = padding_px
        .min(MAX_PADDING_PX)
        .min(max_edge.saturating_sub(1) / 2);
    let win_scale = if window_scale.is_finite() && window_scale > 0.0 {
        window_scale
    } else {
        1.0
    };
    let bw = f64::from(bounds.w.max(1.0));
    let bh = f64::from(bounds.h.max(1.0));
    let avail = f64::from((max_edge - 2 * eff_pad).max(1));
    let mut px_per_world = f64::from(win_scale).min(avail / bw).min(avail / bh);

    let mut w =
        ((bw * px_per_world).ceil() as u64 + 2 * u64::from(eff_pad)).clamp(1, u64::from(max_edge));
    let mut h =
        ((bh * px_per_world).ceil() as u64 + 2 * u64::from(eff_pad)).clamp(1, u64::from(max_edge));

    if w * h > MAX_AREA_PX {
        let area_scale = (MAX_AREA_PX as f64 / (w as f64 * h as f64)).sqrt();
        px_per_world *= area_scale;
        eff_pad = (f64::from(eff_pad) * area_scale).floor() as u32;
        w = ((bw * px_per_world).ceil() as u64 + 2 * u64::from(eff_pad))
            .clamp(1, u64::from(max_edge));
        h = ((bh * px_per_world).ceil() as u64 + 2 * u64::from(eff_pad))
            .clamp(1, u64::from(max_edge));
        while w * h > MAX_AREA_PX {
            if w >= h && w > 1 {
                w -= 1;
            } else if h > 1 {
                h -= 1;
            } else {
                break;
            }
        }
    }

    let width_px = w as u32;
    let height_px = h as u32;
    let logical_w = (width_px as f32 / win_scale).max(1.0);
    let logical_h = (height_px as f32 / win_scale).max(1.0);
    let zoom = ((px_per_world / f64::from(win_scale)) as f32).max(1e-4);
    let pad_world_x = (logical_w / zoom - bounds.w) * 0.5;
    let pad_world_y = (logical_h / zoom - bounds.h) * 0.5;
    Some(RasterGeometry {
        width_px,
        height_px,
        logical_w,
        logical_h,
        camera: EdgelessCamera {
            pan_x: bounds.x - pad_world_x,
            pan_y: bounds.y - pad_world_y,
            zoom,
        },
    })
}

fn unpremultiply_rgba(pixels: &mut [u8]) {
    for px in pixels.chunks_exact_mut(4) {
        let a = px[3];
        if a == 0 {
            px[0] = 0;
            px[1] = 0;
            px[2] = 0;
        } else if a < 255 {
            let alpha = u32::from(a);
            let half = alpha / 2;
            px[0] = ((u32::from(px[0]) * 255 + half) / alpha).min(255) as u8;
            px[1] = ((u32::from(px[1]) * 255 + half) / alpha).min(255) as u8;
            px[2] = ((u32::from(px[2]) * 255 + half) / alpha).min(255) as u8;
        }
    }
}

/// Recovers straight-alpha RGBA when an offscreen renderer ignores
/// `WindowBackgroundAppearance::Transparent` and clears to opaque black.
///
/// For any premultiplied foreground `(F, a)` composited over black (`B = F`) and white
/// (`W = F + (1 - a)`), `1 - a = W - B` holds per channel. When a semi-transparent
/// `background` is requested, the recovered foreground is composited over it before
/// converting to straight alpha.
fn recover_dual_bg_straight_alpha(black: &mut [u8], white: &[u8], background: Option<[u8; 4]>) {
    let bg = background.unwrap_or([0, 0, 0, 0]);
    let bg_a = u32::from(bg[3]);
    for (b, w) in black.chunks_exact_mut(4).zip(white.chunks_exact(4)) {
        let dr = (i32::from(w[0]) - i32::from(b[0])).clamp(0, 255);
        let dg = (i32::from(w[1]) - i32::from(b[1])).clamp(0, 255);
        let db = (i32::from(w[2]) - i32::from(b[2])).clamp(0, 255);
        let fg_a = (255 - (dr + dg + db + 1) / 3).clamp(0, 255) as u32;
        if bg_a == 0 {
            if fg_a == 0 {
                b[0] = 0;
                b[1] = 0;
                b[2] = 0;
                b[3] = 0;
            } else {
                let half = fg_a / 2;
                b[0] = ((u32::from(b[0]) * 255 + half) / fg_a).min(255) as u8;
                b[1] = ((u32::from(b[1]) * 255 + half) / fg_a).min(255) as u8;
                b[2] = ((u32::from(b[2]) * 255 + half) / fg_a).min(255) as u8;
                b[3] = fg_a as u8;
            }
        } else {
            let inv_fg = 255 - fg_a;
            let out_a = ((fg_a * 255 + bg_a * inv_fg + 127) / 255).clamp(1, 255);
            for ch in 0..3 {
                let bg_premul = (u32::from(bg[ch]) * bg_a + 127) / 255;
                let out_premul = u32::from(b[ch]) + (bg_premul * inv_fg + 127) / 255;
                b[ch] = ((out_premul * 255 + out_a / 2) / out_a).min(255) as u8;
            }
            b[3] = out_a as u8;
        }
    }
}

fn crop_and_resize_capture(
    buffer: image::RgbaImage,
    geom: &RasterGeometry,
    viewport: Size<Pixels>,
    win_scale: f32,
) -> image::RgbaImage {
    let vp_w = f32::from(viewport.width).max(1.0);
    let vp_h = f32::from(viewport.height).max(1.0);
    let (read_w, read_h) = if win_scale.is_finite() && win_scale > 0.0 {
        (
            (geom.logical_w * win_scale)
                .round()
                .clamp(1.0, buffer.width() as f32) as u32,
            (geom.logical_h * win_scale)
                .round()
                .clamp(1.0, buffer.height() as f32) as u32,
        )
    } else {
        (
            (geom.logical_w * buffer.width() as f32 / vp_w)
                .round()
                .clamp(1.0, buffer.width() as f32) as u32,
            (geom.logical_h * buffer.height() as f32 / vp_h)
                .round()
                .clamp(1.0, buffer.height() as f32) as u32,
        )
    };
    if buffer.dimensions() == (geom.width_px, geom.height_px)
        && (read_w, read_h) == (geom.width_px, geom.height_px)
    {
        buffer
    } else if (read_w, read_h) == (geom.width_px, geom.height_px) {
        image::imageops::crop_imm(&buffer, 0, 0, read_w, read_h).to_image()
    } else {
        let crop = image::imageops::crop_imm(&buffer, 0, 0, read_w, read_h);
        image::imageops::resize(
            &*crop,
            geom.width_px,
            geom.height_px,
            image::imageops::FilterType::Triangle,
        )
    }
}

struct RasterizeCaptureView {
    view: Entity<PlaygroundView>,
    state: Box<EdgelessCanvasState>,
    snapshot: Arc<PageSnapshot>,
    revisions: (u64, u64),
    utc_offset_minutes: i32,
    bg_hsla: Rc<Cell<Hsla>>,
}

impl Render for RasterizeCaptureView {
    fn render(&mut self, window: &mut Window, cx: &mut Context<Self>) -> impl IntoElement {
        let view = self.view.read(cx);
        let mut palette = view.theme.palette();
        palette.background = self.bg_hsla.get();
        let viewport = window.viewport_size();
        let input = EdgelessRenderInput {
            viewport_width: viewport.width.into(),
            viewport_height: viewport.height.into(),
            ..full_doc_capture::canvas_input(
                view,
                &self.snapshot,
                &palette,
                self.revisions,
                self.utc_offset_minutes,
                window,
            )
        };
        let prepared = prepare_edgeless_scene(&mut self.state, &input, window);
        let canvas = render_edgeless_capture(&mut self.state, prepared, &input, window);
        div()
            .relative()
            .size_full()
            .flex()
            .flex_col()
            .overflow_hidden()
            .font_family(FONT_SANS)
            .text_color(palette.text_primary)
            .child(canvas)
    }
}

impl PlaygroundView {
    /// Rasterize the explicit Edgeless `element_ids` offscreen into PNG bytes and pixel
    /// dimensions `(png_bytes, width_px, height_px)` without mutating the source view's camera,
    /// selection, inline edit state, or clipboard.
    ///
    /// Supported on macOS desktop hosts; returns `Ok(None)` when the view is not in Edgeless
    /// mode, no requested element matches, `max_edge_px == 0`, or the host platform does not
    /// implement `Window::render_to_image`.
    pub fn rasterize_edgeless_elements(
        view: &Entity<Self>,
        element_ids: &[String],
        max_edge_px: u32,
        padding_px: u32,
        background: Option<[u8; 4]>,
        source_window: &mut Window,
        cx: &mut App,
    ) -> Task<Result<Option<(Vec<u8>, u32, u32)>, CaptureError>> {
        if element_ids.is_empty() || max_edge_px == 0 {
            return Task::ready(Ok(None));
        }

        let (mut state, snapshot, revisions, utc_offset_minutes, keep_ids) = {
            let view_state = view.read(cx);
            if view_state.page_id.is_none() || view_state.mode != PlaygroundMode::Edgeless {
                return Task::ready(Ok(None));
            }
            let Some(snapshot) = view_state.snapshot.clone() else {
                return Task::ready(Ok(None));
            };
            if snapshot.root.is_none() {
                return Task::ready(Ok(None));
            }
            let requested: BTreeSet<String> = element_ids
                .iter()
                .filter(|id| !id.is_empty())
                .cloned()
                .collect();
            let (_, keep_ids) = collect_capture_descendants(&snapshot, &requested, false);
            if keep_ids.is_empty() {
                return Task::ready(Ok(None));
            }
            let mut state = Box::new(view_state.new_document_canvas());
            state.camera = EdgelessCamera {
                pan_x: 0.0,
                pan_y: 0.0,
                zoom: 1.0,
            };
            state.camera_initialized = true;
            let palette = view_state.theme.palette();
            let revisions = view_state.preview_revisions();
            let utc_offset_minutes = view_state.local_calendar_clock().1;
            let input = full_doc_capture::canvas_input(
                view_state,
                &snapshot,
                &palette,
                revisions,
                utc_offset_minutes,
                source_window,
            );
            prepare_edgeless_scene(&mut state, &input, source_window);
            (state, snapshot, revisions, utc_offset_minutes, keep_ids)
        };

        let mut combined: Option<WorldRect> = None;
        for item in state.authoring.painted_items.iter() {
            if !keep_ids.contains(&item.id) {
                continue;
            }
            let mut rect = rotated_bounds(item.rect, item.rotate_deg);
            if let Some(title) = item.title_pill_rect {
                rect = rect.union(title);
            }
            combined = Some(combined.map_or(rect, |acc| acc.union(rect)));
        }
        let Some(bounds) = combined.filter(|r| !r.is_empty()) else {
            return Task::ready(Ok(None));
        };
        let Some(geom) = compute_raster_geometry(
            bounds,
            max_edge_px,
            padding_px,
            source_window.scale_factor(),
        ) else {
            return Task::ready(Ok(None));
        };

        state.camera = geom.camera;
        state.camera_initialized = true;
        state.capture_keep_ids = Some(keep_ids);

        let bg_hsla = match background {
            None => Hsla::transparent_black(),
            Some([r, g, b, a]) => Rgba {
                r: f32::from(r) / 255.0,
                g: f32::from(g) / 255.0,
                b: f32::from(b) / 255.0,
                a: f32::from(a) / 255.0,
            }
            .into(),
        };
        let bg_cell = Rc::new(Cell::new(bg_hsla));
        let bg_cell_view = bg_cell.clone();
        let transparent_bg = background.is_none_or(|[_, _, _, a]| a < 255);
        let direction = source_window.layout_direction();
        let view_entity = view.clone();
        let offscreen = cx.open_window(
            WindowOptions {
                titlebar: None,
                show: false,
                focus: false,
                window_background: if transparent_bg {
                    WindowBackgroundAppearance::Transparent
                } else {
                    WindowBackgroundAppearance::Opaque
                },
                window_bounds: Some(WindowBounds::Windowed(Bounds::new(
                    point(px(-6000.0), px(-6000.0)),
                    size(px(geom.logical_w.ceil()), px(geom.logical_h.ceil())),
                ))),
                ..Default::default()
            },
            |window, cx| {
                window.set_root_layout_direction(direction);
                cx.new(|_| RasterizeCaptureView {
                    view: view_entity,
                    state,
                    snapshot,
                    revisions,
                    utc_offset_minutes,
                    bg_hsla: bg_cell_view,
                })
            },
        );
        let offscreen = match offscreen {
            Ok(w) => w,
            Err(err) => return Task::ready(Err(CaptureError::Render(err))),
        };

        let render_result = cx
            .update_window(offscreen.into(), |_, window, cx| {
                let res = (|| {
                    let buffer = window.render_to_image()?;
                    let viewport = window.viewport_size();
                    let win_scale = window.scale_factor();
                    let opaque_fallback =
                        transparent_bg && buffer.as_raw().chunks_exact(4).all(|px| px[3] == 255);
                    if opaque_fallback {
                        let redraw = |bg: Hsla, window: &mut Window, cx: &mut App| {
                            bg_cell.set(bg);
                            window.refresh();
                            let clear = window.draw(cx);
                            let img = window.render_to_image();
                            clear.clear(cx);
                            img
                        };
                        let mut black = if background.is_some() {
                            crop_and_resize_capture(
                                redraw(ui::black(), window, cx)?,
                                &geom,
                                viewport,
                                win_scale,
                            )
                        } else {
                            crop_and_resize_capture(buffer, &geom, viewport, win_scale)
                        };
                        let white = crop_and_resize_capture(
                            redraw(ui::white(), window, cx)?,
                            &geom,
                            viewport,
                            win_scale,
                        );
                        recover_dual_bg_straight_alpha(black.as_mut(), white.as_raw(), background);
                        Ok(black)
                    } else {
                        let mut rgba = crop_and_resize_capture(buffer, &geom, viewport, win_scale);
                        unpremultiply_rgba(rgba.as_mut());
                        Ok(rgba)
                    }
                })();
                window.remove_window();
                res
            })
            .and_then(|inner| inner);

        let rgba = match render_result {
            Ok(img) => img,
            Err(err) => {
                if err.to_string().contains("not implemented") {
                    return Task::ready(Ok(None));
                }
                return Task::ready(Err(CaptureError::Render(err)));
            }
        };

        let (width_px, height_px) = (geom.width_px, geom.height_px);
        cx.background_executor().spawn(async move {
            let mut png_bytes = Vec::new();
            PngEncoder::new(&mut png_bytes)
                .write_image(
                    rgba.as_raw(),
                    width_px,
                    height_px,
                    image::ExtendedColorType::Rgba8,
                )
                .map_err(CaptureError::Encode)?;
            Ok(Some((png_bytes, width_px, height_px)))
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn compute_raster_geometry_clamps_edge_padding_area_and_handles_retina() {
        assert!(
            compute_raster_geometry(WorldRect::new(0.0, 0.0, 100.0, 50.0), 0, 16, 1.0).is_none()
        );
        assert!(compute_raster_geometry(WorldRect::default(), 512, 16, 1.0).is_none());

        // Edge clamp > 4096 and area clamp <= 4_194_304 px.
        let huge =
            compute_raster_geometry(WorldRect::new(0.0, 0.0, 8000.0, 8000.0), 9999, 500, 2.0)
                .expect("clamped huge square");
        assert!(huge.width_px <= MAX_EDGE_PX && huge.height_px <= MAX_EDGE_PX);
        assert!(u64::from(huge.width_px) * u64::from(huge.height_px) <= MAX_AREA_PX);

        // Wide aspect ratio respects both edge and area caps.
        let wide =
            compute_raster_geometry(WorldRect::new(0.0, 0.0, 10_000.0, 3000.0), 4096, 32, 2.0)
                .expect("clamped wide");
        assert!(wide.width_px <= MAX_EDGE_PX && wide.height_px <= MAX_EDGE_PX);
        assert!(u64::from(wide.width_px) * u64::from(wide.height_px) <= MAX_AREA_PX);

        // Retina 2x produces crisp 2x pixels without blowing up small elements.
        let small =
            compute_raster_geometry(WorldRect::new(100.0, 200.0, 150.0, 80.0), 1024, 16, 2.0)
                .expect("small retina");
        assert_eq!((small.width_px, small.height_px), (332, 192));
        assert!((small.logical_w - 166.0).abs() < 1e-3);
        assert!((small.logical_h - 96.0).abs() < 1e-3);
        assert!((small.camera.zoom - 1.0).abs() < 1e-3);
    }

    #[test]
    fn unpremultiply_rgba_restores_straight_alpha_and_zeros_transparent_rgb() {
        let mut buf = [
            10, 20, 30, 0, // transparent -> zeroed
            64, 128, 32, 128, // 50% alpha -> doubled
            200, 100, 50, 255, // opaque -> unchanged
        ];
        unpremultiply_rgba(&mut buf);
        assert_eq!(&buf[0..4], &[0, 0, 0, 0]);
        assert_eq!(&buf[4..8], &[128, 255, 64, 128]);
        assert_eq!(&buf[8..12], &[200, 100, 50, 255]);
    }

    #[test]
    fn recover_dual_bg_straight_alpha_reconstructs_transparent_semitransparent_and_opaque() {
        let mut black = [
            0, 0, 0, 255, // empty background
            100, 50, 0, 255, // ~50% alpha (fg straight ~[200, 100, 0], a=128)
            40, 180, 220, 255, // opaque foreground
        ];
        let white = [
            255, 255, 255, 255, // empty background over white
            227, 177, 127, 255, // premul + (255 - 128) = +127
            40, 180, 220, 255, // opaque unchanged over white
        ];
        recover_dual_bg_straight_alpha(&mut black, &white, None);
        assert_eq!(&black[0..4], &[0, 0, 0, 0]);
        assert_eq!(&black[4..8], &[199, 100, 0, 128]);
        assert_eq!(&black[8..12], &[40, 180, 220, 255]);
    }
}
