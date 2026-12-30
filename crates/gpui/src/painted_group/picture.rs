//! A group drawn into a texture there and then, where the renderer keeps none for it (Windows and
//! Linux). It is shown like any other texture written on the GPU, so a frame that shows it draws
//! one sprite.

use super::{PaintedGroup, states};
use crate::{
    Bounds, DevicePixels, DynamicTexture, Hsla, Pixels, Point, Rgba, Size, Window,
    fast::dynamic_textures,
};
use anyhow::Result;
use std::rc::Rc;

/// The texture of a [`GroupPicture`], with smaller levels of itself down to a 32nd or so of its
/// size, so that it can be shown that small without flickering. Freed when dropped.
pub trait GroupTexture {
    /// What it is painted by.
    fn texture(&self) -> DynamicTexture;
    /// Whether it is still there: the graphics device it was made on can be lost.
    fn is_current(&self) -> bool;
    /// How many times it could be halved with a level to spare.
    fn halvings_left(&self) -> u32;
    /// A copy without the `halvings` biggest levels.
    fn halved(&self, halvings: u32) -> Result<Rc<dyn GroupTexture>>;
    /// The biggest level's pixels as BGRA rows without gaps, top row first.
    fn read_back(&self) -> Result<Vec<u8>>;
}

/// A picture of a [`PaintedGroup`], opaque. Made by [`Window::draw_group`].
pub struct GroupPicture {
    texture: Rc<dyn GroupTexture>,
    size: Size<Pixels>,
    halvings: u32,
    _states: Option<Rc<states::HeldStates>>,
}

impl GroupPicture {
    /// The size the group was recorded at.
    pub fn size(&self) -> Size<Pixels> {
        self.size
    }

    /// The scale up to which it is sharp.
    pub fn sharp_to(&self) -> f32 {
        0.5f32.powi(self.halvings as i32)
    }

    /// Whether it still shows anything. If not, draw the group again.
    pub fn is_current(&self) -> bool {
        self.texture.is_current()
    }

    /// Gives back the memory it only needs to be shown bigger than `scale`, about three quarters
    /// for every halving.
    pub fn reduce_to(&mut self, scale: f32) -> Result<()> {
        let wanted = (self.sharp_to() / scale.max(f32::EPSILON)).log2().floor();
        let halvings = (wanted.max(0.) as u32).min(self.texture.halvings_left());
        if halvings > 0 {
            self.texture = self.texture.halved(halvings)?;
            self.halvings += halvings;
        }
        Ok(())
    }

    /// Gives up the element states of its view. For a picture that is kept while its view is not
    /// drawn for long: every frame looks for the states held with a picture.
    pub fn forget_states(&mut self) {
        self._states = None;
    }

    /// Its size in device pixels, and its pixels as BGRA rows without gaps, top row first. This
    /// waits for the graphics device, so do it while nothing moves.
    pub fn read_back(&self) -> Result<(Size<DevicePixels>, Vec<u8>)> {
        Ok((self.texture.texture().size(), self.texture.read_back()?))
    }
}

impl Window {
    /// Draws a group into a texture at once, on `background`, which is taken as opaque.
    ///
    /// Do this in the frame the group was made in: it names glyphs and images by their place in the
    /// window's atlas, which something else may have later. The picture does not depend on them, so
    /// the group can be dropped. Like the group, it keeps the element states of its view.
    pub fn draw_group(&mut self, group: &PaintedGroup, background: Hsla) -> Result<GroupPicture> {
        let background = Rgba::from(background.alpha(1.));
        let size = group
            .content
            .map(|side| DevicePixels(side.0.round() as i32));
        anyhow::ensure!(
            size.width.0 > 0 && size.height.0 > 0,
            "a group without a size has no picture"
        );
        let texture = self
            .platform_window
            .draw_group(&group.scene, size, background)?;
        Ok(GroupPicture {
            texture,
            size: group.size,
            halvings: 0,
            _states: group._states.clone(),
        })
    }

    /// Shows a picture with its top left corner at `origin`, at `scale` of its size, clipped to the
    /// current content mask. Only call this while painting.
    ///
    /// Its place is not rounded to device pixels, so that it moves and grows evenly.
    pub fn paint_group_picture(
        &mut self,
        picture: &GroupPicture,
        origin: Point<Pixels>,
        scale: f32,
    ) -> Result<()> {
        let factor = self.scale_factor();
        let bounds = Bounds::new(origin.scale(factor), picture.size.scale(factor * scale));
        dynamic_textures::paint_scaled(self, bounds, picture.texture.texture(), Default::default())
    }
}
