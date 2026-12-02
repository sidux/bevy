//! Provides shadow cascade configuration and construction helpers.

use bevy_camera::{Camera, Projection};
use bevy_ecs::{entity::EntityHashMap, prelude::*};
use bevy_math::{ops, Mat4, Vec3, Vec3A, Vec4};
use bevy_reflect::prelude::*;
use bevy_transform::components::GlobalTransform;

use crate::{DirectionalLight, DirectionalLightShadowMap};

/// Controls how cascaded shadow mapping works.
/// Prefer using [`CascadeShadowConfigBuilder`] to construct an instance.
///
/// ```
/// # use bevy_light::CascadeShadowConfig;
/// # use bevy_light::CascadeShadowConfigBuilder;
/// # use bevy_utils::default;
/// #
/// let config: CascadeShadowConfig = CascadeShadowConfigBuilder {
///   maximum_distance: 100.0,
///   ..default()
/// }.into();
/// ```
#[derive(Component, Clone, Debug, Reflect)]
#[reflect(Component, Default, Debug, Clone)]
pub struct CascadeShadowConfig {
    /// The (positive) distance to the far boundary of each cascade.
    pub bounds: Vec<f32>,
    /// The proportion of overlap each cascade has with the previous cascade.
    pub overlap_proportion: f32,
    /// The (positive) distance to the near boundary of the first cascade.
    pub minimum_distance: f32,
}

impl Default for CascadeShadowConfig {
    fn default() -> Self {
        CascadeShadowConfigBuilder::default().into()
    }
}

fn calculate_cascade_bounds(
    num_cascades: usize,
    nearest_bound: f32,
    shadow_maximum_distance: f32,
) -> Vec<f32> {
    if num_cascades == 1 {
        return vec![shadow_maximum_distance];
    }
    let base = ops::powf(
        shadow_maximum_distance / nearest_bound,
        1.0 / (num_cascades - 1) as f32,
    );
    (0..num_cascades)
        .map(|i| nearest_bound * ops::powf(base, i as f32))
        .collect()
}

/// Builder for [`CascadeShadowConfig`].
#[derive(Clone)]
pub struct CascadeShadowConfigBuilder {
    /// The number of shadow cascades.
    /// More cascades increases shadow quality by mitigating perspective aliasing - a phenomenon where areas
    /// nearer the camera are covered by fewer shadow map texels than areas further from the camera, causing
    /// blocky looking shadows.
    ///
    /// This does come at the cost increased rendering overhead, however this overhead is still less
    /// than if you were to use fewer cascades and much larger shadow map textures to achieve the
    /// same quality level.
    ///
    /// In case rendered geometry covers a relatively narrow and static depth relative to camera, it may
    /// make more sense to use fewer cascades and a higher resolution shadow map texture as perspective aliasing
    /// is not as much an issue. Be sure to adjust `minimum_distance` and `maximum_distance` appropriately.
    pub num_cascades: usize,
    /// The minimum shadow distance, which can help improve the texel resolution of the first cascade.
    /// Areas nearer to the camera than this will likely receive no shadows.
    ///
    /// NOTE: Due to implementation details, this usually does not impact shadow quality as much as
    /// `first_cascade_far_bound` and `maximum_distance`. At many view frustum field-of-views, the
    /// texel resolution of the first cascade is dominated by the width / height of the view frustum plane
    /// at `first_cascade_far_bound` rather than the depth of the frustum from `minimum_distance` to
    /// `first_cascade_far_bound`.
    pub minimum_distance: f32,
    /// The maximum shadow distance.
    /// Areas further from the camera than this will likely receive no shadows.
    pub maximum_distance: f32,
    /// Sets the far bound of the first cascade, relative to the view origin.
    /// In-between cascades will be exponentially spaced relative to the maximum shadow distance.
    /// NOTE: This is ignored if there is only one cascade, the maximum distance takes precedence.
    pub first_cascade_far_bound: f32,
    /// Sets the overlap proportion between cascades.
    /// The overlap is used to make the transition from one cascade's shadow map to the next
    /// less abrupt by blending between both shadow maps.
    pub overlap_proportion: f32,
}

impl CascadeShadowConfigBuilder {
    /// Returns the cascade config as specified by this builder.
    pub fn build(&self) -> CascadeShadowConfig {
        assert!(
            self.num_cascades > 0,
            "num_cascades must be positive, but was {}",
            self.num_cascades
        );
        assert!(
            self.minimum_distance >= 0.0,
            "minimum_distance must be non-negative, but was {}",
            self.minimum_distance
        );
        assert!(
            self.num_cascades == 1 || self.minimum_distance < self.first_cascade_far_bound,
            "minimum_distance must be less than first_cascade_far_bound, but was {}",
            self.minimum_distance
        );
        assert!(
            self.maximum_distance > self.minimum_distance,
            "maximum_distance must be greater than minimum_distance, but was {}",
            self.maximum_distance
        );
        assert!(
            (0.0..1.0).contains(&self.overlap_proportion),
            "overlap_proportion must be in [0.0, 1.0) but was {}",
            self.overlap_proportion
        );
        CascadeShadowConfig {
            bounds: calculate_cascade_bounds(
                self.num_cascades,
                self.first_cascade_far_bound,
                self.maximum_distance,
            ),
            overlap_proportion: self.overlap_proportion,
            minimum_distance: self.minimum_distance,
        }
    }
}

impl Default for CascadeShadowConfigBuilder {
    fn default() -> Self {
        // The defaults are chosen to be similar to be Unity, Unreal, and Godot.
        // Unity: first cascade far bound = 10.05, maximum distance = 150.0
        // Unreal Engine 5: maximum distance = 200.0
        // Godot: first cascade far bound = 10.0, maximum distance = 100.0
        Self {
            // Currently only support one cascade in WebGL 2.
            num_cascades: if cfg!(all(
                feature = "webgl",
                target_arch = "wasm32",
                not(feature = "webgpu")
            )) {
                1
            } else {
                4
            },
            minimum_distance: 0.1,
            maximum_distance: 150.0,
            first_cascade_far_bound: 10.0,
            overlap_proportion: 0.2,
        }
    }
}

impl From<CascadeShadowConfigBuilder> for CascadeShadowConfig {
    fn from(builder: CascadeShadowConfigBuilder) -> Self {
        builder.build()
    }
}

/// A [`DirectionalLight`]'s per-view list of [`Cascade`]s.
#[derive(Component, Clone, Debug, Default, Reflect)]
#[reflect(Component, Debug, Default, Clone)]
pub struct Cascades {
    /// Map from a view to the configuration of each of its [`Cascade`]s.
    pub cascades: EntityHashMap<Vec<Cascade>>,
}

/// A single cascade of a view's shadow map cascade. Several of these are
/// used to cover most of the view to ensure most geometry gets shadows, with
/// some overlap for blending at cascade transitions. Farther away cascades
/// are larger and have a lower effective shadowmap texel per world unit
/// resolution. All cascades have the same pixel dimensions however.
#[derive(Clone, Debug, Default, Reflect)]
#[reflect(Clone, Default)]
pub struct Cascade {
    /// The transform of the light, i.e. the view to world matrix.
    pub world_from_cascade: Mat4,
    /// The orthographic projection for this cascade.
    pub clip_from_cascade: Mat4,
    /// The view-projection matrix for this cascade, converting world space into light clip space.
    /// Importantly, this is derived and stored separately from `view_transform` and `projection` to
    /// ensure shadow stability.
    pub clip_from_world: Mat4,
    /// Size of each shadow map texel in world units.
    pub texel_size: f32,
    /// With [`CascadeSnap`]: the point this cascade's shadow casters choose their LOD level
    /// ([`bevy_camera::visibility::VisibilityRange`]) from, the camera position snapped to the cascade's grid, so that
    /// the levels drawn only change when the cascade's matrices do. `None`: the camera's own choice.
    pub lod_origin: Option<Vec3>,
}

/// On a [`DirectionalLight`]: fits each cascade to a world-aligned grid of `1 / cells` of its size, instead of
/// following the camera texel by texel. The cascade grows by one grid step (so it still covers the camera's frustum
/// slice; its texels get `1 + 1 / cells` times larger) and its matrices only change when the camera crosses a grid
/// line. In a static scene its shadow map is then reused between those crossings (see the shadow cache in
/// `bevy_pbr`), much as Unreal's virtual shadow maps keep pages that did not change.
#[derive(Component, Clone, Copy, Debug, Reflect)]
#[reflect(Component, Debug, Clone)]
pub struct CascadeSnap {
    /// Grid steps across a cascade (default 8).
    pub cells: f32,
}

impl Default for CascadeSnap {
    fn default() -> Self {
        Self { cells: 8.0 }
    }
}

/// Sets up [`Cascades`] for all shadow mapped [`DirectionalLight`]s.
pub fn build_directional_light_cascades(
    directional_light_shadow_map: Res<DirectionalLightShadowMap>,
    views: Query<(Entity, &GlobalTransform, &Projection, &Camera)>,
    mut lights: Query<(
        &GlobalTransform,
        &DirectionalLight,
        &CascadeShadowConfig,
        &mut Cascades,
        Option<&CascadeSnap>,
    )>,
) {
    let views = views
        .iter()
        .filter_map(|(entity, transform, projection, camera)| {
            if camera.is_active {
                Some((entity, projection, transform.to_matrix()))
            } else {
                None
            }
        })
        .collect::<Vec<_>>();

    for (transform, directional_light, cascades_config, mut cascades, snap) in &mut lights {
        if !directional_light.shadow_maps_enabled {
            continue;
        }
        cascades.cascades.clear();

        // It is very important to the numerical and thus visual stability of shadows that
        // `world_from_light` has orthogonal upper-left 3x3 and zero translation.
        // Even though only the direction (i.e. rotation) of the light matters, we don't constrain
        // users to not change any other aspects of the transform - there's no guarantee
        // `transform.to_matrix()` will give us a matrix with our desired properties.
        // Instead, we directly create a good matrix from just the rotation.
        let world_from_light = Mat4::from_quat(transform.rotation());
        // The transpose is the inverse for orthogonal matrices.
        let light_from_world = world_from_light.transpose();

        for (view_entity, projection, world_from_view) in views.iter().copied() {
            let light_view_from_camera = light_from_world * world_from_view;
            let overlap_factor = 1.0 - cascades_config.overlap_proportion;
            let far_bounds = cascades_config.bounds.iter();
            let near_bounds = [cascades_config.minimum_distance]
                .into_iter()
                .chain(far_bounds.clone().map(|bound| overlap_factor * bound));
            let view_cascades = near_bounds
                .zip(far_bounds)
                .map(|(near_bound, far_bound)| {
                    // Negate bounds as -z is camera forward direction.
                    let corners = projection.get_frustum_corners(-near_bound, -far_bound);
                    calculate_cascade(
                        corners,
                        directional_light_shadow_map.size as f32,
                        world_from_light,
                        light_view_from_camera,
                        snap.map(|snap| (snap.cells, world_from_view.w_axis.truncate())),
                    )
                })
                .collect();
            cascades.cascades.insert(view_entity, view_cascades);
        }
    }
}

/// Returns a [`Cascade`] for the frustum defined by `frustum_corners`.
///
/// The corner vertices should be specified in the following order:
/// first the bottom right, top right, top left, bottom left for the near plane, then similar for the far plane.
///
/// See this [reference](https://developer.download.nvidia.com/SDK/10.5/opengl/src/cascaded_shadow_maps/doc/cascaded_shadow_maps.pdf) for more details.
fn calculate_cascade(
    frustum_corners: [Vec3A; 8],
    cascade_texture_size: f32,
    world_from_light: Mat4,
    light_from_camera: Mat4,
    // `CascadeSnap`: grid steps across the cascade, and the camera's world position.
    snap: Option<(f32, Vec3)>,
) -> Cascade {
    let mut min = Vec3A::splat(f32::MAX);
    let mut max = Vec3A::splat(f32::MIN);
    for corner_camera_view in frustum_corners {
        let corner_light_view = light_from_camera.transform_point3a(corner_camera_view);
        min = min.min(corner_light_view);
        max = max.max(corner_light_view);
    }

    // NOTE: Use the larger of the frustum slice far plane diagonal and body diagonal lengths as this
    //       will be the maximum possible projection size. Use the ceiling to get an integer which is
    //       very important for floating point stability later. It is also important that these are
    //       calculated using the original camera space corner positions for floating point precision
    //       as even though the lengths using corner_light_view above should be the same, precision can
    //       introduce small but significant differences.
    // NOTE: The size remains the same unless the view frustum or cascade configuration is modified.
    let body_diagonal = (frustum_corners[0] - frustum_corners[6]).length_squared();
    let far_plane_diagonal = (frustum_corners[4] - frustum_corners[6]).length_squared();
    let mut cascade_diameter = body_diagonal.max(far_plane_diagonal).sqrt().ceil();
    // `CascadeSnap`: a whole-unit grid step; the cascade grows by one step to cover the slice wherever it snaps.
    let snap = snap.map(|(cells, camera)| {
        let step = (cascade_diameter / cells.max(1.0)).ceil().max(1.0);
        cascade_diameter += step;
        (step, camera)
    });

    // NOTE: If we ensure that cascade_texture_size is a power of 2, then as we made cascade_diameter an
    //       integer, cascade_texel_size is then an integer multiple of a power of 2 and can be
    //       exactly represented in a floating point value.
    let cascade_texel_size = cascade_diameter / cascade_texture_size;
    // NOTE: For shadow stability it is very important that the near_plane_center is at integer
    //       multiples of the texel size to be exactly representable in a floating point value.
    let mut near_plane_center = Vec3A::new(
        (0.5 * (min.x + max.x) / cascade_texel_size).floor() * cascade_texel_size,
        (0.5 * (min.y + max.y) / cascade_texel_size).floor() * cascade_texel_size,
        // NOTE: max.z is the near plane for right-handed y-up
        max.z,
    );
    let mut lod_origin = None;
    if let Some((step, camera)) = snap {
        // Centre on the grid (then on a texel), near and far planes on the grid: the same matrices for every camera
        // position within a cell.
        let on_grid = |v: f32| (v / step).round() * step;
        let on_texel = |v: f32| (v / cascade_texel_size).floor() * cascade_texel_size;
        near_plane_center = Vec3A::new(
            on_texel(on_grid(0.5 * (min.x + max.x))),
            on_texel(on_grid(0.5 * (min.y + max.y))),
            (max.z / step).ceil() * step,
        );
        min.z = (min.z / step).floor() * step;
        max.z = near_plane_center.z;
        lod_origin = Some((camera / step).round() * step);
    }

    // It is critical for `cascade_from_world` to be stable. So rather than forming `world_from_cascade`
    // and inverting it, which risks instability due to numerical precision, we directly form
    // `cascade_from_world` as the reference material suggests.
    let world_from_light_transpose = world_from_light.transpose();
    let cascade_from_world = Mat4::from_cols(
        world_from_light_transpose.x_axis,
        world_from_light_transpose.y_axis,
        world_from_light_transpose.z_axis,
        (-near_plane_center).extend(1.0),
    );
    let world_from_cascade = Mat4::from_cols(
        world_from_light.x_axis,
        world_from_light.y_axis,
        world_from_light.z_axis,
        world_from_light * near_plane_center.extend(1.0),
    );

    // Right-handed orthographic projection, centered at `near_plane_center`.
    // NOTE: This is different from the reference material, as we use reverse Z.
    let r = (max.z - min.z).recip();
    let clip_from_cascade = Mat4::from_cols(
        Vec4::new(2.0 / cascade_diameter, 0.0, 0.0, 0.0),
        Vec4::new(0.0, 2.0 / cascade_diameter, 0.0, 0.0),
        Vec4::new(0.0, 0.0, r, 0.0),
        Vec4::new(0.0, 0.0, 1.0, 1.0),
    );

    let clip_from_world = clip_from_cascade * cascade_from_world;
    Cascade {
        world_from_cascade,
        clip_from_cascade,
        clip_from_world,
        texel_size: cascade_texel_size,
        lod_origin,
    }
}

/// Updates a [`DirectionalLight`]'s far cascades less often than every frame: cascade `i >= first` is rebuilt (and
/// its shadow map rendered) on one frame out of `interval`, the far cascades taking turns; in between it keeps its
/// previous matrices, so the map rendered then stays valid and its shadow pass is skipped.
///
/// Far cascades are the most expensive to render (they cover the most geometry) and the least sensitive to
/// staleness: the camera moves little relative to their size. The cost: a caster that moves shows its shadow in
/// those cascades up to `interval - 1` frames late. Changing the light, its [`CascadeShadowConfig`] or the
/// [`DirectionalLightShadowMap`] rebuilds every cascade.
#[derive(Component, Clone, Copy, Debug, Reflect)]
#[reflect(Component, Debug, Clone)]
pub struct StaggeredCascades {
    /// The first cascade that is not rebuilt every frame.
    pub first: usize,
    /// How many frames each staggered cascade keeps its map (1: every frame, i.e. off).
    pub interval: u32,
}

impl Default for StaggeredCascades {
    fn default() -> Self {
        Self {
            first: 2,
            interval: 2,
        }
    }
}

/// What [`stagger_directional_light_cascades`] keeps between frames for a light with [`StaggeredCascades`].
#[derive(Component, Clone, Debug, Default)]
pub struct StaggeredCascadesState {
    frame: u32,
    previous: EntityHashMap<Vec<Cascade>>,
    /// Bit `i`: cascade `i` kept last frame's matrices this frame (for every view), so its map can be reused.
    pub frozen: u32,
}

/// Puts back last frame's matrices into the cascades of a [`StaggeredCascades`] light that are not due this frame.
/// Runs right after [`build_directional_light_cascades`], so frusta, visibility and the shadow uniforms all follow.
pub fn stagger_directional_light_cascades(
    mut commands: Commands,
    shadow_map: Res<DirectionalLightShadowMap>,
    mut lights: Query<(
        Entity,
        &StaggeredCascades,
        Ref<DirectionalLight>,
        Ref<CascadeShadowConfig>,
        Ref<GlobalTransform>,
        &mut Cascades,
        Option<&mut StaggeredCascadesState>,
    )>,
) {
    for (entity, stagger, light, config, transform, mut cascades, state) in &mut lights {
        let Some(mut state) = state else {
            commands.entity(entity).insert(StaggeredCascadesState {
                previous: cascades.cascades.clone(),
                ..Default::default()
            });
            continue;
        };
        state.frame = state.frame.wrapping_add(1);
        state.frozen = 0;
        let reset = !light.shadow_maps_enabled
            || light.is_changed()
            || config.is_changed()
            || transform.is_changed()
            || shadow_map.is_changed()
            || stagger.interval <= 1;
        if !reset {
            let frame = state.frame;
            let mut frozen = u32::MAX;
            for (view, view_cascades) in cascades.bypass_change_detection().cascades.iter_mut() {
                let mut view_frozen = 0;
                if let Some(previous) = state.previous.get(view)
                    && previous.len() == view_cascades.len()
                {
                    for (i, cascade) in view_cascades.iter_mut().enumerate().skip(stagger.first) {
                        // The staggered cascades take turns: each is due one frame out of `interval`.
                        if (frame.wrapping_add(i as u32)) % stagger.interval != 0 {
                            *cascade = previous[i].clone();
                            view_frozen |= 1 << i;
                        }
                    }
                }
                frozen &= view_frozen;
            }
            state.frozen = if cascades.cascades.is_empty() {
                0
            } else {
                frozen
            };
        }
        state.previous.clone_from(&cascades.cascades);
    }
}
