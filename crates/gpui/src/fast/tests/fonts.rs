//! What a window draws once fonts were added: text may measure and look
//! differently then, and the lines the last frame was laid out with are gone
//! from the line layout cache. See [`crate::fast::retained::begin_frame`].

use std::{
    borrow::Cow,
    cell::Cell,
    rc::Rc,
    sync::{
        Arc,
        atomic::{AtomicBool, Ordering},
    },
};

use super::oracle::GlyphBoxTextSystem;
use crate::{
    App, AppContext as _, Bounds, Context, DevicePixels, Entity, Font, FontId, FontMetrics,
    FontRun, GlyphId, IntoElement, LineLayout, NoopTextSystem, ParentElement as _, Pixels,
    PlatformTextSystem, Render, RenderGlyphParams, Result, Size, StyleRefinement, Styled as _,
    TestAppContext, TextRenderingMode, TextRun, Window, WindowHandle, canvas, div, font, px,
};

const FAMILY: &str = "Late";
const LATE: FontId = FontId(7);

/// A text system with one family that is only there once fonts were added,
/// and is twice as wide as the font that stands in for it until then.
struct LateFontTextSystem {
    glyphs: GlyphBoxTextSystem,
    added: AtomicBool,
}

impl PlatformTextSystem for LateFontTextSystem {
    fn add_fonts(&self, _: Vec<Cow<'static, [u8]>>) -> Result<()> {
        self.added.store(true, Ordering::SeqCst);
        Ok(())
    }

    fn all_font_names(&self) -> Vec<String> {
        self.glyphs.all_font_names()
    }

    fn font_id(&self, descriptor: &Font) -> Result<FontId> {
        if descriptor.family != FAMILY {
            return self.glyphs.font_id(descriptor);
        }
        anyhow::ensure!(self.added.load(Ordering::SeqCst), "not added yet");
        Ok(LATE)
    }

    fn font_metrics(&self, font_id: FontId) -> FontMetrics {
        self.glyphs.font_metrics(font_id)
    }

    fn typographic_bounds(&self, font_id: FontId, glyph_id: GlyphId) -> Result<Bounds<f32>> {
        self.glyphs.typographic_bounds(font_id, glyph_id)
    }

    fn advance(&self, font_id: FontId, glyph_id: GlyphId) -> Result<Size<f32>> {
        self.glyphs.advance(font_id, glyph_id)
    }

    fn glyph_for_char(&self, font_id: FontId, ch: char) -> Option<GlyphId> {
        self.glyphs.glyph_for_char(font_id, ch)
    }

    fn glyph_raster_bounds(&self, params: &RenderGlyphParams) -> Result<Bounds<DevicePixels>> {
        self.glyphs.glyph_raster_bounds(params)
    }

    fn rasterize_glyph(
        &self,
        params: &RenderGlyphParams,
        raster_bounds: Bounds<DevicePixels>,
    ) -> Result<(Size<DevicePixels>, Vec<u8>)> {
        self.glyphs.rasterize_glyph(params, raster_bounds)
    }

    fn layout_line(&self, text: &str, font_size: Pixels, runs: &[FontRun]) -> LineLayout {
        let mut line = self.glyphs.layout_line(text, font_size, runs);
        if runs.first().is_some_and(|run| run.font_id == LATE) {
            line.width = line.width * 2.;
            for glyph in line.runs.iter_mut().flat_map(|run| &mut run.glyphs) {
                glyph.position.x = glyph.position.x * 2.;
            }
        }
        line
    }

    fn recommended_rendering_mode(&self, font_id: FontId, font_size: Pixels) -> TextRenderingMode {
        self.glyphs.recommended_rendering_mode(font_id, font_size)
    }
}

/// A view with text in [`FAMILY`], which also shapes a line as it paints.
struct Label {
    builds: Rc<Cell<usize>>,
}

impl Render for Label {
    fn render(&mut self, _: &mut Window, _: &mut Context<Self>) -> impl IntoElement {
        self.builds.set(self.builds.get() + 1);
        div()
            .size_full()
            .font_family(FAMILY)
            .child("label")
            .child(canvas(
                |_, _, _| {},
                |_, _, window, _| {
                    let run = TextRun {
                        len: "painted".len(),
                        font: font(FAMILY),
                        ..Default::default()
                    };
                    window
                        .text_system()
                        .shape_line("painted".into(), px(10.), &[run], None);
                },
            ))
    }
}

/// A view with text in [`FAMILY`] around a [`Label`].
struct Around {
    label: Entity<Label>,
    builds: Rc<Cell<usize>>,
}

impl Render for Around {
    fn render(&mut self, _: &mut Window, _: &mut Context<Self>) -> impl IntoElement {
        self.builds.set(self.builds.get() + 1);
        div()
            .size_full()
            .flex()
            .font_family(FAMILY)
            .child(div().w(px(100.)).h(px(20.)).child(self.label.clone()))
            .child("around")
    }
}

/// How a [`Host`] places its views, and so how they are drawn again from the
/// last frame.
#[derive(Clone, Copy, Debug, PartialEq)]
enum Placed {
    /// The label as a cached view.
    Cached,
    /// The label as a plain view, whose layout is reused before it is
    /// prepainted.
    Plain,
    /// The label inside [`Around`], which is drawn again around it once the
    /// label alone changed.
    Around,
}

/// When the next frame of a [`Host`] adds fonts, if it does.
#[derive(Clone, Copy, Debug, PartialEq)]
enum AddsFonts {
    No,
    /// Before its views are laid out.
    Rendering,
    /// Between their layout and their prepaint.
    BeforePrepaint,
    /// Between their prepaint and their paint.
    AfterPrepaint,
}

struct Host {
    label: Entity<Label>,
    around: Entity<Around>,
    placed: Placed,
    adds_fonts: AddsFonts,
}

impl Render for Host {
    fn render(&mut self, _: &mut Window, cx: &mut Context<Self>) -> impl IntoElement {
        let adds_fonts = std::mem::replace(&mut self.adds_fonts, AddsFonts::No);
        if adds_fonts == AddsFonts::Rendering {
            add_fonts(cx);
        }
        let adds_fonts_at = move |here: AddsFonts| {
            canvas(
                move |_, _, cx| {
                    if adds_fonts == here {
                        add_fonts(cx);
                    }
                },
                |_, _, _, _| {},
            )
        };
        let views = div().w(px(200.)).h(px(20.));
        div()
            .size(px(300.))
            .child(adds_fonts_at(AddsFonts::BeforePrepaint))
            .child(match self.placed {
                Placed::Cached => views.child(
                    self.label
                        .clone()
                        .cached(StyleRefinement::default().size_full()),
                ),
                Placed::Plain => views.child(self.label.clone()),
                Placed::Around => views.child(self.around.clone()),
            })
            .child(adds_fonts_at(AddsFonts::AfterPrepaint))
    }
}

fn add_fonts(cx: &App) {
    cx.text_system().add_fonts(Vec::new()).unwrap();
}

fn context() -> TestAppContext {
    TestAppContext::with_text_system(Arc::new(LateFontTextSystem {
        glyphs: GlyphBoxTextSystem(NoopTextSystem),
        added: AtomicBool::new(false),
    }))
}

struct Opened {
    window: WindowHandle<Host>,
    /// How many times the label was rendered.
    label: Rc<Cell<usize>>,
    /// How many times the view around it was.
    around: Rc<Cell<usize>>,
}

fn open(cx: &mut TestAppContext, placed: Placed) -> Opened {
    let label = Rc::new(Cell::new(0));
    let around = Rc::new(Cell::new(0));
    let window = cx.add_window({
        let (label, around) = (label.clone(), around.clone());
        move |window, cx| {
            window.set_view_retention(placed != Placed::Cached);
            let label = cx.new(|_| Label { builds: label });
            Host {
                around: cx.new(|_| Around {
                    label: label.clone(),
                    builds: around,
                }),
                label,
                placed,
                adds_fonts: AddsFonts::No,
            }
        }
    });
    Opened {
        window,
        label,
        around,
    }
}

/// Draws one frame, the host rendered again and adding fonts when it says,
/// and the label too if it `changed`, and returns what it holds, sorted: a
/// window sorts glyphs by the order it first drew them in.
fn draw(
    cx: &mut TestAppContext,
    opened: &Opened,
    adds_fonts: AddsFonts,
    changed: bool,
) -> Vec<String> {
    // A test draws the windows an update leaves dirty as the update ends.
    opened
        .window
        .update(cx, |host, _, cx| {
            host.adds_fonts = adds_fonts;
            if changed {
                host.label.update(cx, |_, cx| cx.notify());
            }
            cx.notify();
        })
        .unwrap();
    cx.update_window(opened.window.into(), |_, window, _| {
        let mut frame = window.describe_rendered_frame();
        frame.sort();
        frame
    })
    .unwrap()
}

/// What a window opened now draws.
fn drawn_anew(cx: &mut TestAppContext, placed: Placed) -> Vec<String> {
    let opened = open(cx, placed);
    draw(cx, &opened, AddsFonts::No, false)
}

/// Fonts added between two frames, as another window's first draw adds the
/// fonts it needs: the next frame draws a view in the font it asked for
/// rather than again in the one that stood in, and the frames after it draw
/// it again from the last frame as before.
#[test]
fn fonts_added_between_frames_draw_a_view_in_the_font_it_asked_for() {
    for placed in [Placed::Cached, Placed::Plain] {
        let mut cx = context();
        let opened = open(&mut cx, placed);
        let stood_in = draw(&mut cx, &opened, AddsFonts::No, false);
        assert_eq!(draw(&mut cx, &opened, AddsFonts::No, false), stood_in);
        assert_eq!(opened.label.get(), 1, "{placed:?}: drawn from last frame");

        cx.update(|cx| add_fonts(cx));
        let added = draw(&mut cx, &opened, AddsFonts::No, false);
        assert_ne!(added, stood_in, "{placed:?}");
        assert_eq!(added, drawn_anew(&mut cx, placed), "{placed:?}");
        assert_eq!(opened.label.get(), 2, "{placed:?}");

        assert_eq!(
            draw(&mut cx, &opened, AddsFonts::No, false),
            added,
            "{placed:?}"
        );
        assert_eq!(opened.label.get(), 2, "{placed:?}: drawn from last frame");
    }
}

/// Fonts added while a frame is built, as the first chat opened adds its own,
/// before a view that would be drawn from the last frame is prepainted,
/// whether or not its layout already was reused.
#[test]
fn fonts_added_before_a_view_is_prepainted_draw_it_in_the_font_it_asked_for() {
    for placed in [Placed::Cached, Placed::Plain] {
        for adds_fonts in [AddsFonts::Rendering, AddsFonts::BeforePrepaint] {
            let mut cx = context();
            let opened = open(&mut cx, placed);
            draw(&mut cx, &opened, AddsFonts::No, false);
            let added = draw(&mut cx, &opened, adds_fonts, false);
            let anew = drawn_anew(&mut cx, placed);
            assert_eq!(added, anew, "{placed:?}, {adds_fonts:?}");
            let next = draw(&mut cx, &opened, AddsFonts::No, false);
            assert_eq!(next, anew, "{placed:?}, {adds_fonts:?}");
        }
    }
}

/// The same for a view that would be drawn again around the one in it that
/// changed: it is built after all. The changed one is built with the layout,
/// so when the fonts come after that, it shows them on the next frame.
#[test]
fn fonts_added_before_a_view_is_drawn_around_a_changed_one_draw_both_anew() {
    for adds_fonts in [AddsFonts::Rendering, AddsFonts::BeforePrepaint] {
        let mut cx = context();
        let opened = open(&mut cx, Placed::Around);
        draw(&mut cx, &opened, AddsFonts::No, false);
        draw(&mut cx, &opened, AddsFonts::No, true);
        assert_eq!(opened.label.get(), 2);
        assert_eq!(opened.around.get(), 1, "drawn again around the label");

        let added = draw(&mut cx, &opened, adds_fonts, true);
        assert_eq!(opened.around.get(), 2, "{adds_fonts:?}: built after all");
        let anew = drawn_anew(&mut cx, Placed::Around);
        if adds_fonts == AddsFonts::Rendering {
            assert_eq!(added, anew);
        }
        let next = draw(&mut cx, &opened, AddsFonts::No, false);
        assert_eq!(next, anew, "{adds_fonts:?}");
    }
}

/// Fonts added once a view was already drawn from the last frame, as far as
/// its prepaint goes: that frame shows it as it was, the next one in the font
/// it asked for.
#[test]
fn fonts_added_after_a_view_was_reused_draw_it_anew_on_the_next_frame() {
    for placed in [Placed::Cached, Placed::Plain] {
        let mut cx = context();
        let opened = open(&mut cx, placed);
        let stood_in = draw(&mut cx, &opened, AddsFonts::No, false);
        let same = draw(&mut cx, &opened, AddsFonts::AfterPrepaint, false);
        assert_eq!(same, stood_in, "{placed:?}");
        let added = draw(&mut cx, &opened, AddsFonts::No, false);
        assert_ne!(added, stood_in, "{placed:?}");
        assert_eq!(added, drawn_anew(&mut cx, placed), "{placed:?}");
    }
}
