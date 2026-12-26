use blocksuite_playground_doc::schema::{MindmapNodeSpec, SurfaceElementSpec};

use super::*;

fn resolve_rasterize(
    ui: &Ui,
    handle: &EditorHandle,
    ids: &[String],
    max_edge_px: u32,
    padding_px: u32,
    background: Option<[u8; 4]>,
) -> Result<Option<RasterizedCanvasImage>, EditorError> {
    let slot: Rc<RefCell<Option<Result<Option<RasterizedCanvasImage>, EditorError>>>> =
        Rc::new(RefCell::new(None));
    let task = ui.window(|window, cx| {
        handle.edgeless_rasterize_elements(ids, max_edge_px, padding_px, background, window, cx)
    });
    let slot_bg = slot.clone();
    ui.app(|cx| {
        cx.foreground_executor()
            .spawn(async move {
                *slot_bg.borrow_mut() = Some(task.await);
            })
            .detach();
    });
    ui.platform.run_until_parked();
    slot.borrow_mut()
        .take()
        .expect("rasterize task must resolve")
}

#[test]
fn editor_handle_edgeless_rasterize_elements_renders_and_preserves_view_state() {
    let ui = Ui::new();
    let handle = ui.handle().expect("handle of the shown document");

    // In Page mode, returns `Ok(None)` without opening any window.
    let win_before = ui.app(|cx| cx.windows().len());
    assert_eq!(
        resolve_rasterize(&ui, &handle, &["any".into()], 512, 16, None).unwrap(),
        None
    );
    assert_eq!(ui.app(|cx| cx.windows().len()), win_before);

    // Switch to Edgeless and populate Shape + Note + Mindmap.
    ui.view(|view, _, cx| view.set_mode_immediate(playground::PlaygroundMode::Edgeless, cx));
    ui.frame();

    ui.app(|cx| {
        handle.edit_page(cx, |page| {
            let sid = page.ensure_surface_block(1)?;
            page.add_surface_element(
                &sid,
                "rast-shape",
                "z0",
                SurfaceElementSpec::Shape {
                    shape_type: "rect".into(),
                    xywh: PageDocSession::format_xywh([1200.0, 900.0, 220.0, 120.0]),
                    seed: 21,
                    filled: true,
                    text: Some("Raster Shape".into()),
                },
                2,
            )?;
            page.add_surface_element(
                &sid,
                "rast-mm-root",
                "z1",
                SurfaceElementSpec::Shape {
                    shape_type: "rect".into(),
                    xywh: PageDocSession::format_xywh([1520.0, 900.0, 160.0, 56.0]),
                    seed: 22,
                    filled: true,
                    text: Some("Mindmap Root".into()),
                },
                3,
            )?;
            page.add_surface_element(
                &sid,
                "rast-mm-child",
                "z2",
                SurfaceElementSpec::Shape {
                    shape_type: "rect".into(),
                    xywh: PageDocSession::format_xywh([1780.0, 900.0, 160.0, 56.0]),
                    seed: 23,
                    filled: true,
                    text: Some("Mindmap Child".into()),
                },
                4,
            )?;
            page.add_surface_element(
                &sid,
                "rast-mindmap",
                "z3",
                SurfaceElementSpec::Mindmap {
                    seed: 24,
                    style: 1,
                    layout_type: 0,
                    children: vec![
                        (
                            "rast-mm-root".into(),
                            MindmapNodeSpec {
                                index: "a0".into(),
                                parent: None,
                                collapsed: false,
                            },
                        ),
                        (
                            "rast-mm-child".into(),
                            MindmapNodeSpec {
                                index: "a1".into(),
                                parent: Some("rast-mm-root".into()),
                                collapsed: false,
                            },
                        ),
                    ],
                },
                5,
            )?;
            Ok(())
        })
    })
    .unwrap();
    ui.frame();

    // Guard cases: empty IDs, unknown IDs, max_edge_px == 0.
    for (case, ids, max_edge) in [
        ("empty ids", vec![], 512),
        ("unknown ids", vec!["no-such-element".into()], 512),
        ("zero max edge", vec!["rast-shape".into()], 0),
    ] {
        assert_eq!(
            resolve_rasterize(&ui, &handle, &ids, max_edge, 16, None).unwrap(),
            None,
            "{case}"
        );
    }

    // Record camera, selection, inline edit, clipboard, and window count to assert zero mutation.
    assert!(
        ui.app(|cx| handle.edgeless_select_and_focus(&["rast-shape".into()], cx))
            .unwrap()
    );
    ui.frame();
    ui.view(|view, window, cx| assert!(view.edgeless_begin_inline_edit("rast-shape", window, cx)));
    ui.frame();
    assert!(ui.has("edgeless.inline_edit"));
    ui.app(|cx| cx.write_to_clipboard(ui::ClipboardItem::new_string("sentinel-clip".into())));
    let cam_before = ui.view(|view, _, _| view.edgeless_camera());
    let sel_before = ui.app(|cx| handle.selection_snapshot(cx)).unwrap();

    // 1. Transparent background (`None`) with Shape + Mindmap container.
    let transparent = resolve_rasterize(
        &ui,
        &handle,
        &["rast-shape".into(), "rast-mindmap".into()],
        1024,
        24,
        None,
    )
    .unwrap()
    .expect("transparent raster");
    assert!(transparent.png_bytes.starts_with(b"\x89PNG\r\n\x1a\n"));
    let decoded_t = image::load_from_memory(&transparent.png_bytes)
        .expect("decode transparent png")
        .to_rgba8();
    assert_eq!(
        decoded_t.dimensions(),
        (transparent.width_px, transparent.height_px)
    );
    assert!(transparent.width_px <= 1024 && transparent.height_px <= 1024);
    assert!(u64::from(transparent.width_px) * u64::from(transparent.height_px) <= 4_194_304);
    for (cx, cy) in [
        (0, 0),
        (transparent.width_px - 1, 0),
        (0, transparent.height_px - 1),
        (transparent.width_px - 1, transparent.height_px - 1),
    ] {
        assert_eq!(
            decoded_t.get_pixel(cx, cy).0[3],
            0,
            "corner ({cx},{cy}) must be transparent"
        );
    }
    assert!(
        decoded_t.pixels().any(|p| p.0[3] > 0),
        "transparent raster must contain non-transparent element ink"
    );

    // 2. Explicit white background (`Some([255, 255, 255, 255])`).
    let white = resolve_rasterize(
        &ui,
        &handle,
        &["rast-shape".into(), "rast-mindmap".into()],
        1024,
        24,
        Some([255, 255, 255, 255]),
    )
    .unwrap()
    .expect("white raster");
    let decoded_w = image::load_from_memory(&white.png_bytes)
        .expect("decode white png")
        .to_rgba8();
    assert_eq!(decoded_w.dimensions(), (white.width_px, white.height_px));
    for (cx, cy) in [
        (0, 0),
        (white.width_px - 1, 0),
        (0, white.height_px - 1),
        (white.width_px - 1, white.height_px - 1),
    ] {
        assert_eq!(
            decoded_w.get_pixel(cx, cy).0,
            [255, 255, 255, 255],
            "corner ({cx},{cy}) must be solid white"
        );
    }
    assert!(
        decoded_w.pixels().any(|p| p.0 != [255, 255, 255, 255]),
        "white raster must contain rendered element ink"
    );

    // Optional sample dump for visual review when `W18E_SAMPLE_OUT_DIR` is set.
    if let Ok(dir) = std::env::var("W18E_SAMPLE_OUT_DIR") {
        let out = std::path::PathBuf::from(dir);
        let _ = std::fs::create_dir_all(&out);
        std::fs::write(out.join("w18e-transparent.png"), &transparent.png_bytes).unwrap();
        std::fs::write(out.join("w18e-white.png"), &white.png_bytes).unwrap();
    }

    // 3. Explicit single Mindmap child node renders ONLY that node (narrower than whole mindmap).
    let whole_mm = resolve_rasterize(&ui, &handle, &["rast-mindmap".into()], 1024, 16, None)
        .unwrap()
        .expect("whole mindmap");
    let single_node = resolve_rasterize(&ui, &handle, &["rast-mm-child".into()], 1024, 16, None)
        .unwrap()
        .expect("single mindmap node");
    assert!(
        single_node.width_px < whole_mm.width_px,
        "single mindmap node ({}) must not expand to whole mindmap ({})",
        single_node.width_px,
        whole_mm.width_px
    );

    // 4. Verify zero disturbance to camera, selection, inline edit, clipboard, and window count.
    let cam_after = ui.view(|view, _, _| view.edgeless_camera());
    assert!((cam_after.pan_x - cam_before.pan_x).abs() < 1e-4);
    assert!((cam_after.pan_y - cam_before.pan_y).abs() < 1e-4);
    assert!((cam_after.zoom - cam_before.zoom).abs() < 1e-4);
    assert_eq!(
        ui.app(|cx| handle.selection_snapshot(cx))
            .unwrap()
            .edgeless_selection,
        sel_before.edgeless_selection
    );
    assert!(ui.has("edgeless.inline_edit"));
    assert_eq!(
        ui.app(|cx| cx.read_from_clipboard().and_then(|item| item.text())),
        Some("sentinel-clip".into())
    );
    assert_eq!(ui.app(|cx| cx.windows().len()), win_before);

    // 5. During shell render and after navigating away, returns `Err(EditorError::Stale)`.
    let render_slot: Rc<RefCell<Option<Result<Option<RasterizedCanvasImage>, EditorError>>>> =
        Rc::new(RefCell::new(None));
    let render_slot_bg = render_slot.clone();
    ui.shell(|shell, window, cx| {
        let _rendering = shell.rendering_contributions();
        let task =
            handle.edgeless_rasterize_elements(&["rast-shape".into()], 512, 16, None, window, cx);
        cx.foreground_executor()
            .spawn(async move {
                *render_slot_bg.borrow_mut() = Some(task.await);
            })
            .detach();
    });
    ui.platform.run_until_parked();
    assert!(matches!(
        render_slot.borrow_mut().take(),
        Some(Err(EditorError::Stale))
    ));
    ui.shell(|shell, _, cx| {
        shell.state.navigate_active_pane(DesktopRoute::AllDocs);
        cx.notify();
    });
    ui.frame();
    assert!(matches!(
        resolve_rasterize(&ui, &handle, &["rast-shape".into()], 512, 16, None),
        Err(EditorError::Stale)
    ));
}
