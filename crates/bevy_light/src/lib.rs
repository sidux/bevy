//! Provides component types for lighting a bevy scene. This includes the usual
//! directional, point, and spot lights, as well as light probes, atmosphere,
//! other volumetrics, and shadow configuration.

extern crate alloc;

use bevy_app::{App, Plugin, PostUpdate, Update};
use bevy_asset::{AssetApp, AssetEventSystems};
use bevy_camera::{
    primitives::{Aabb, CascadesFrusta, CubemapFrusta, Frustum, Sphere},
    visibility::{
        CascadesVisibleEntities, CubemapVisibleEntities, InheritedVisibility, NoCpuCulling,
        NoFrustumCulling, RenderLayers, ViewVisibility, VisibilityRange, VisibilitySystems,
        VisibleEntities, VisibleEntityRanges, VisibleMeshEntities,
    },
    Camera, Camera3d, CameraUpdateSystems, RenderTarget, ShadowLodOrigin,
};
use bevy_ecs::{
    entity::{EntityHashMap, EntityHashSet},
    prelude::*,
    system::{QueryLens, SystemParam},
};
#[cfg(feature = "bevy_gizmos")]
use bevy_gizmos::frustum::FrustumGizmoSystems;
use bevy_log::warn_once;
use bevy_math::{Vec3A, Vec4};
use bevy_mesh::Mesh3d;
use bevy_reflect::prelude::*;
use bevy_transform::{components::GlobalTransform, TransformSystems};
use bevy_utils::Parallel;
use core::{any::TypeId, mem, ops::DerefMut};
use smallvec::{smallvec, SmallVec};

pub mod cluster;
use cluster::assign::assign_objects_to_clusters;
pub use cluster::ClusteredDecal;
mod ambient_light;
pub use ambient_light::{AmbientLight, GlobalAmbientLight};
use bevy_camera::visibility::SetViewVisibility;

mod probe;
pub use probe::{
    automatically_add_parallax_correction_components, AtmosphereEnvironmentMapLight,
    EnvironmentMapLight, GeneratedEnvironmentMapLight, IrradianceVolume, LightProbe,
    ParallaxCorrection, Skybox,
};
pub mod atmosphere;
pub use atmosphere::Atmosphere;
mod volumetric;
pub use volumetric::{FogVolume, VolumetricFog, VolumetricLight};
pub mod cascade;
use cascade::build_directional_light_cascades;
pub use cascade::{
    CascadeShadowConfig, CascadeShadowConfigBuilder, CascadeSnap, Cascades, StaggeredCascades,
    StaggeredCascadesState,
};
mod point_light;
pub use point_light::{
    update_point_light_frusta, PointLight, PointLightShadowMap, PointLightTexture,
};
mod spot_light;
pub use spot_light::{
    orthonormalize, spot_light_clip_from_view, spot_light_world_from_view,
    update_spot_light_frusta, SpotLight, SpotLightTexture,
};
mod directional_light;
pub use directional_light::{
    update_directional_light_frusta, DirectionalLight, DirectionalLightShadowMap,
    DirectionalLightTexture, SunDisk,
};
mod rect_light;
pub use rect_light::RectLight;
/// Provides gizmo drawing for visualizing light positions.
#[cfg(feature = "bevy_gizmos")]
pub mod gizmos;

/// The light prelude.
///
/// This includes the most common types in this crate, re-exported for your convenience.
pub mod prelude {
    #[doc(hidden)]
    pub use crate::{
        light_consts, AmbientLight, DirectionalLight, EnvironmentMapLight,
        GeneratedEnvironmentMapLight, GlobalAmbientLight, LightProbe, PointLight, RectLight,
        SpotLight,
    };

    #[doc(hidden)]
    #[cfg(feature = "bevy_gizmos")]
    pub use crate::gizmos::{LightGizmoColor, LightGizmoConfigGroup, ShowLightGizmo};
}

use crate::{
    atmosphere::{extract_chromatic_phase_textures, ScatteringMedium},
    cluster::{add_light_probe_and_decal_aabbs, ClusterVisibilityClass, Clusters},
    directional_light::validate_shadow_map_size,
    point_light::update_point_light_bounding_spheres,
    spot_light::update_spot_light_bounding_spheres,
};

/// Constants for operating with the light units: lumens, and lux.
pub mod light_consts {
    /// Approximations for converting the wattage of lamps to lumens.
    ///
    /// The **lumen** (symbol: **lm**) is the unit of [luminous flux], a measure
    /// of the total quantity of [visible light] emitted by a source per unit of
    /// time, in the [International System of Units] (SI).
    ///
    /// For more information, see [wikipedia](https://en.wikipedia.org/wiki/Lumen_(unit))
    ///
    /// [luminous flux]: https://en.wikipedia.org/wiki/Luminous_flux
    /// [visible light]: https://en.wikipedia.org/wiki/Visible_light
    /// [International System of Units]: https://en.wikipedia.org/wiki/International_System_of_Units
    pub mod lumens {
        /// The conversion factor used to determine how many lumens a typical LED light of a given wattage produces.
        pub const LUMENS_PER_LED_WATTS: f32 = 90.0;
        /// The conversion factor used to determine how many lumens a typical incandescent light of a given wattage produces.
        pub const LUMENS_PER_INCANDESCENT_WATTS: f32 = 13.8;
        /// The conversion factor used to determine how many lumens a typical halogen light of a given wattage produces.
        pub const LUMENS_PER_HALOGEN_WATTS: f32 = 19.8;
        /// 1,000,000 lumens is a very large "cinema light" capable of registering brightly at Bevy's
        /// default [`bevy_camera::Exposure::BLENDER`] exposure level. For "indoor lighting" with a lower exposure,
        /// this would be way too bright.
        pub const VERY_LARGE_CINEMA_LIGHT: f32 = 1_000_000.0;
    }

    /// Predefined for lux values in several locations.
    ///
    /// The **lux** (symbol: **lx**) is the unit of [illuminance], or [luminous flux] per unit area,
    /// in the [International System of Units] (SI). It is equal to one lumen per square meter.
    ///
    /// For more information, see [wikipedia](https://en.wikipedia.org/wiki/Lux)
    ///
    /// [illuminance]: https://en.wikipedia.org/wiki/Illuminance
    /// [luminous flux]: https://en.wikipedia.org/wiki/Luminous_flux
    /// [International System of Units]: https://en.wikipedia.org/wiki/International_System_of_Units
    pub mod lux {
        /// The amount of light (lux) in a moonless, overcast night sky. (starlight)
        pub const MOONLESS_NIGHT: f32 = 0.0001;
        /// The amount of light (lux) during a full moon on a clear night.
        pub const FULL_MOON_NIGHT: f32 = 0.05;
        /// The amount of light (lux) during the dark limit of civil twilight under a clear sky.
        pub const CIVIL_TWILIGHT: f32 = 3.4;
        /// The amount of light (lux) in family living room lights.
        pub const LIVING_ROOM: f32 = 50.;
        /// The amount of light (lux) in an office building's hallway/toilet lighting.
        pub const HALLWAY: f32 = 80.;
        /// The amount of light (lux) in very dark overcast day
        pub const DARK_OVERCAST_DAY: f32 = 100.;
        /// The amount of light (lux) in an office.
        pub const OFFICE: f32 = 320.;
        /// The amount of light (lux) during sunrise or sunset on a clear day.
        pub const CLEAR_SUNRISE: f32 = 400.;
        /// The amount of light (lux) on an overcast day; typical TV studio lighting
        pub const OVERCAST_DAY: f32 = 1000.;
        /// The amount of light (lux) from ambient daylight (not direct sunlight).
        /// This is the default for [`DirectionalLight`](crate::DirectionalLight)s in Bevy.
        pub const AMBIENT_DAYLIGHT: f32 = 10_000.;
        /// The amount of light (lux) in full daylight (not direct sun).
        pub const FULL_DAYLIGHT: f32 = 20_000.;
        /// The amount of light (lux) in direct sunlight.
        pub const DIRECT_SUNLIGHT: f32 = 100_000.;
        /// The amount of light (lux) of raw sunlight, not filtered by the atmosphere.
        pub const RAW_SUNLIGHT: f32 = 130_000.;
    }
}

/// Sets up all the light visibility and clustering infrastructure needed for rendering lights.
#[derive(Default)]
pub struct LightPlugin;

impl Plugin for LightPlugin {
    fn build(&self, app: &mut App) {
        app.init_resource::<GlobalAmbientLight>()
            .init_resource::<DirectionalLightShadowMap>()
            .init_resource::<PointLightShadowMap>()
            .init_asset::<ScatteringMedium>()
            .register_required_components::<Camera3d, Clusters>()
            .configure_sets(
                PostUpdate,
                SimulationLightSystems::CheckLightVisibility
                    .ambiguous_with(SimulationLightSystems::CheckLightVisibility),
            )
            .configure_sets(
                PostUpdate,
                SimulationLightSystems::AssignLightsToClusters
                    .before(bevy_app::TransformGizmoRenderStep),
            )
            .add_systems(Update, automatically_add_parallax_correction_components)
            .add_systems(
                PostUpdate,
                (
                    validate_shadow_map_size.before(build_directional_light_cascades),
                    assign_objects_to_clusters
                        .in_set(SimulationLightSystems::AssignLightsToClusters)
                        .after(TransformSystems::Propagate)
                        .after(VisibilitySystems::CheckVisibility)
                        .after(CameraUpdateSystems),
                    update_directional_light_frusta
                        .in_set(SimulationLightSystems::UpdateLightFrusta)
                        // This must run after CheckVisibility because it relies on `ViewVisibility`
                        .after(VisibilitySystems::CheckVisibility)
                        .after(TransformSystems::Propagate)
                        .after(SimulationLightSystems::UpdateDirectionalLightCascades)
                        // We assume that no entity will be both a directional light and a spot light,
                        // so these systems will run independently of one another.
                        // FIXME: Add an archetype invariant for this https://github.com/bevyengine/bevy/issues/1481.
                        .ambiguous_with(update_spot_light_frusta),
                    update_point_light_frusta
                        .in_set(SimulationLightSystems::UpdateLightFrusta)
                        .after(TransformSystems::Propagate)
                        .after(SimulationLightSystems::AssignLightsToClusters),
                    #[cfg(feature = "bevy_gizmos")]
                    update_spot_light_frusta
                        .in_set(SimulationLightSystems::UpdateLightFrusta)
                        .before(FrustumGizmoSystems)
                        .after(TransformSystems::Propagate)
                        .after(SimulationLightSystems::AssignLightsToClusters),
                    #[cfg(not(feature = "bevy_gizmos"))]
                    update_spot_light_frusta
                        .in_set(SimulationLightSystems::UpdateLightFrusta)
                        .after(TransformSystems::Propagate)
                        .after(SimulationLightSystems::AssignLightsToClusters),
                    (
                        check_dir_light_mesh_visibility,
                        check_point_light_mesh_visibility,
                    )
                        .in_set(SimulationLightSystems::CheckLightVisibility)
                        .after(VisibilitySystems::CalculateBounds)
                        .after(TransformSystems::Propagate)
                        .after(SimulationLightSystems::UpdateLightFrusta)
                        // Lights can "see" entities and mark them as visible. This is done to
                        // correctly render shadows for entities that are not in view of a camera,
                        // but must be renderable to cast shadows. Because of this, we need to check
                        // entity visibility and mark as visible before they can be hidden.
                        .after(VisibilitySystems::CheckVisibility)
                        .before(VisibilitySystems::MarkNewlyHiddenEntitiesInvisible),
                    (
                        update_point_light_bounding_spheres.after(TransformSystems::Propagate),
                        update_spot_light_bounding_spheres.after(TransformSystems::Propagate),
                        add_light_probe_and_decal_aabbs,
                    )
                        .in_set(SimulationLightSystems::UpdateBounds)
                        .before(VisibilitySystems::UpdateFrusta),
                    build_directional_light_cascades
                        .in_set(SimulationLightSystems::UpdateDirectionalLightCascades)
                        .after(TransformSystems::Propagate)
                        .before(bevy_app::TransformGizmoRenderStep)
                        .after(CameraUpdateSystems),
                    cascade::stagger_directional_light_cascades
                        .in_set(SimulationLightSystems::UpdateDirectionalLightCascades)
                        .after(build_directional_light_cascades),
                    extract_chromatic_phase_textures.after(AssetEventSystems),
                ),
            );

        #[cfg(feature = "bevy_gizmos")]
        app.add_plugins(gizmos::LightGizmoPlugin);
    }
}

/// A convenient alias for `Or<(With<PointLight>, With<SpotLight>,
/// With<DirectionalLight>, With<RectLight>)>`, for use with [`bevy_camera::visibility::VisibleEntities`].
pub type WithLight = Or<(
    With<PointLight>,
    With<SpotLight>,
    With<DirectionalLight>,
    With<RectLight>,
)>;

/// Add this component to make a [`Mesh3d`] not cast shadows.
#[derive(Debug, Component, Reflect, Default, Clone, PartialEq)]
#[reflect(Component, Default, Debug, Clone, PartialEq)]
pub struct NotShadowCaster;
/// Add this component to make a [`Mesh3d`] not receive shadows.
///
/// **Note:** If you're using diffuse transmission, setting [`NotShadowReceiver`] will
/// cause both “regular” shadows as well as diffusely transmitted shadows to be disabled,
/// even when [`TransmittedShadowReceiver`] is being used.
#[derive(Debug, Component, Reflect, Default, Clone)]
#[reflect(Component, Default, Debug)]
pub struct NotShadowReceiver;
/// Add this component to make a [`Mesh3d`] using a PBR material with `StandardMaterial::diffuse_transmission > 0.0`
/// receive shadows on its diffuse transmission lobe. (i.e. its “backside”)
///
/// Not enabled by default, as it requires carefully setting up `StandardMaterial::thickness`
/// (and potentially even baking a thickness texture!) to match the geometry of the mesh, in order to avoid self-shadow artifacts.
///
/// **Note:** Using [`NotShadowReceiver`] overrides this component.
#[derive(Debug, Component, Reflect, Default, Clone)]
#[reflect(Component, Default, Debug)]
pub struct TransmittedShadowReceiver;

/// Add this component to a [`Camera3d`]
/// to control how to anti-alias shadow edges.
///
/// The different modes use different approaches to
/// [Percentage Closer Filtering](https://developer.nvidia.com/gpugems/gpugems/part-ii-lighting-and-shadows/chapter-11-shadow-map-antialiasing).
#[derive(Debug, Component, Reflect, Clone, Copy, PartialEq, Eq, Default)]
#[reflect(Component, Default, Debug, PartialEq, Clone)]
pub enum ShadowFilteringMethod {
    /// Hardware 2x2.
    ///
    /// Fast but poor quality.
    Hardware2x2,
    /// Approximates a fixed Gaussian blur, good when TAA isn't in use.
    ///
    /// Good quality, good performance.
    ///
    /// For directional and spot lights, this uses a [method by Ignacio Castaño
    /// for *The Witness*] using 9 samples and smart filtering to achieve the same
    /// as a regular 5x5 filter kernel.
    ///
    /// [method by Ignacio Castaño for *The Witness*]: https://web.archive.org/web/20230210095515/http://the-witness.net/news/2013/09/shadow-mapping-summary-part-1/
    #[default]
    Gaussian,
    /// A randomized filter that varies over time, good when TAA is in use.
    ///
    /// Good quality when used with `TemporalAntiAliasing`
    /// and good performance.
    ///
    /// For directional and spot lights, this uses a [method by Jorge Jimenez for
    /// *Call of Duty: Advanced Warfare*] using 8 samples in spiral pattern,
    /// randomly-rotated by interleaved gradient noise with spatial variation.
    ///
    /// [method by Jorge Jimenez for *Call of Duty: Advanced Warfare*]: https://www.iryoku.com/next-generation-post-processing-in-call-of-duty-advanced-warfare/
    Temporal,
}

/// System sets used to run light-related systems.
#[derive(Debug, Hash, PartialEq, Eq, Clone, SystemSet)]
pub enum SimulationLightSystems {
    /// The set that adds AABBs and bounding spheres to clustered objects.
    UpdateBounds,
    /// After this set, all lights have been clustered.
    AssignLightsToClusters,
    /// After this set, all directional light cascades are up to date.
    UpdateDirectionalLightCascades,
    /// After this set, the frusta of shadow-casting point lights, spot lights, and directional lights are up to date.
    UpdateLightFrusta,
    /// System order ambiguities between systems in this set are ignored:
    /// the order of systems within this set is irrelevant, as the various visibility-checking systems
    /// assumes that their operations are irreversible during the frame.
    CheckLightVisibility,
}

/// Updates the visibility for [`DirectionalLight`]s so that shadow map
/// rendering can work.
///
/// This only processes entities without [`NoCpuCulling`]. Entities with
/// [`NoCpuCulling`] receive no view-specific processing in the main world.
pub fn check_dir_light_mesh_visibility(
    mut commands: Commands,
    mut directional_lights: Query<
        (
            Entity,
            &DirectionalLight,
            &CascadesFrusta,
            &mut CascadesVisibleEntities,
            Option<&RenderLayers>,
            &ViewVisibility,
            Option<&Cascades>,
        ),
        Without<SpotLight>,
    >,
    visible_entity_query: Query<
        (
            Entity,
            &InheritedVisibility,
            Option<&RenderLayers>,
            Option<&Aabb>,
            Option<&GlobalTransform>,
            Option<&VisibilityRange>,
            Has<NoFrustumCulling>,
        ),
        (
            Without<NotShadowCaster>,
            Without<DirectionalLight>,
            Without<NoCpuCulling>,
            With<Mesh3d>,
        ),
    >,
    visible_entity_ranges: Option<Res<VisibleEntityRanges>>,
    mut defer_visible_entities_queue: Local<Parallel<Vec<Entity>>>,
    mut view_visible_entities_queue: Local<Parallel<Vec<Vec<Entity>>>>,
    changed_lights: Query<
        (),
        (
            With<DirectionalLight>,
            Or<(Changed<DirectionalLight>, Changed<RenderLayers>)>,
        ),
    >,
    mut caster_changes: ShadowCasterChanges,
    mut reuse: Local<CascadeVisibilityReuse>,
) {
    let visible_entity_ranges = visible_entity_ranges.as_deref();

    // A cascade keeps its visible meshes when its frustum and LOD origin are the same as on the previous run and
    // nothing else changed (see `CascadeVisibilityReuse`).
    let casters_changed = caster_changes.any();
    let camera_ranges = !caster_changes.ranged.is_empty();
    let unbounded_ranges = !caster_changes.ranged_unbounded.is_empty();
    let mut previous = mem::take(&mut reuse.cascades);
    reuse.bits.clear();
    let mut kept_any = false;

    for (
        light_entity,
        directional_light,
        frusta,
        mut visible_entities,
        maybe_view_mask,
        light_view_visibility,
        cascades,
    ) in &mut directional_lights
    {
        // (Only through `DerefMut` when the lists need fixing: an untouched component is not extracted again.)
        let stale = visible_entities
            .entities
            .iter()
            .any(|(view, cascades)| frusta.frusta.get(view).is_none_or(|f| f.len() != cascades.len()))
            || frusta
                .frusta
                .keys()
                .any(|view| !visible_entities.entities.contains_key(view));
        let mut views_to_remove = Vec::new();
        for (view, cascade_view_entities) in visible_entities
            .entities
            .iter_mut()
            .filter(|_| stale)
        {
            match frusta.frusta.get(view) {
                Some(view_frusta) => {
                    cascade_view_entities.resize(view_frusta.len(), Default::default());
                }
                None => views_to_remove.push(*view),
            };
        }
        for (view, frusta) in frusta.frusta.iter().filter(|_| stale) {
            visible_entities
                .entities
                .entry(*view)
                .or_insert_with(|| vec![VisibleMeshEntities::default(); frusta.len()]);
        }

        for v in views_to_remove {
            visible_entities.entities.remove(&v);
        }

        // NOTE: If shadow mapping is disabled for the light then it must have no visible entities
        if !directional_light.shadow_maps_enabled || !light_view_visibility.get() {
            visible_entities.entities.clear();
            continue;
        }

        let view_mask = maybe_view_mask.unwrap_or_default();
        let light_changed = changed_lights.contains(light_entity);
        let mut previous_views = previous.remove(&light_entity).unwrap_or_default();
        let mut views = EntityHashMap::default();

        for (view, view_frusta) in &frusta.frusta {
            // Resize any per-thread buffer left at a stale state from a prior frame.
            // Threads receiving no work this frame won't run the `init` closure from `par_iter`, and without this
            // their buffer might be indexed out-of-bounds during collection if the number of cascades has increased.
            for thread_queue in view_visible_entities_queue.iter_mut() {
                thread_queue.resize(view_frusta.len(), Vec::default());
            }

            // `CascadeSnap`: each cascade picks LOD levels from its own snapped origin.
            let lod_origins: SmallVec<[Option<Vec3A>; 4]> = (0..view_frusta.len())
                .map(|i| {
                    cascades
                        .and_then(|c| c.cascades.get(view))
                        .and_then(|c| c.get(i))
                        .and_then(|c| c.lod_origin)
                        .map(Vec3A::from)
                })
                .collect();
            let snapped = lod_origins.iter().any(Option::is_some);

            let keys: Vec<CascadeKey> = view_frusta
                .iter()
                .zip(&lod_origins)
                .map(|(frustum, origin)| (frustum.0.half_spaces.map(|h| h.normal_d()), *origin))
                .collect();
            let previous_keys = previous_views.remove(view);
            let keep: SmallVec<[bool; 4]> = keys
                .iter()
                .enumerate()
                .map(|(i, key)| {
                    !casters_changed
                        && !light_changed
                        && previous_keys.as_ref().is_some_and(|p| p.get(i) == Some(key))
                        && if key.1.is_some() {
                            !unbounded_ranges
                        } else {
                            !camera_ranges
                        }
                })
                .collect();
            views.insert(*view, keys);
            if let Some(cascades) = visible_entities.entities.get(view) {
                for (cascade, visible) in cascades.iter().enumerate() {
                    if keep[cascade] {
                        mark_entities(&mut reuse.bits, &visible.entities);
                        kept_any = true;
                    }
                }
            }
            if keep.iter().all(|kept| *kept) {
                continue;
            }

            visible_entity_query.par_iter().for_each_init(
                || {
                    let mut entities = view_visible_entities_queue.borrow_local_mut();
                    entities.resize(view_frusta.len(), Vec::default());
                    (defer_visible_entities_queue.borrow_local_mut(), entities)
                },
                |(defer_visible_entities_local_queue, view_visible_entities_local_queue),
                 (
                    entity,
                    inherited_visibility,
                    maybe_entity_mask,
                    maybe_aabb,
                    maybe_transform,
                    maybe_range,
                    has_no_frustum_culling,
                )| {
                    if !inherited_visibility.get() {
                        return;
                    }

                    let entity_mask = maybe_entity_mask.unwrap_or_default();
                    if !view_mask.intersects(entity_mask) {
                        return;
                    }

                    // Check visibility ranges (from the camera; per cascade with `CascadeSnap`).
                    let in_camera_range = maybe_range.is_none()
                        || visible_entity_ranges.is_none_or(|visible_entity_ranges| {
                            visible_entity_ranges.entity_is_in_range_of_view(entity, *view)
                        });
                    if !in_camera_range && !(snapped && maybe_aabb.is_some()) {
                        return;
                    }
                    let in_cascade_range = |cascade: usize| match (maybe_range, lod_origins[cascade]) {
                        (Some(range), Some(origin)) => {
                            let position = match (range.use_aabb, maybe_aabb, maybe_transform) {
                                (true, Some(aabb), Some(t)) => t.affine().transform_point3a(aabb.center),
                                (_, _, Some(t)) => t.translation_vec3a(),
                                _ => origin,
                            };
                            !range.is_culled(position.distance(origin))
                        }
                        _ => in_camera_range,
                    };

                    if let (Some(aabb), Some(transform)) = (maybe_aabb, maybe_transform) {
                        let mut visible = false;
                        for (cascade, (frustum, frustum_visible_entities)) in view_frusta
                            .iter()
                            .zip(view_visible_entities_local_queue.iter_mut())
                            .enumerate()
                        {
                            if keep[cascade] || !in_cascade_range(cascade) {
                                continue;
                            }
                            // Disable near-plane culling, as a shadow caster could lie before the near plane.
                            if !has_no_frustum_culling
                                && !frustum.intersects_obb(aabb, &transform.affine(), false, true)
                            {
                                continue;
                            }
                            visible = true;

                            frustum_visible_entities.push(entity);
                        }
                        if visible {
                            defer_visible_entities_local_queue.push(entity);
                        }
                    } else {
                        defer_visible_entities_local_queue.push(entity);
                        for (cascade, frustum_visible_entities) in
                            view_visible_entities_local_queue.iter_mut().enumerate()
                        {
                            if !keep[cascade] {
                                frustum_visible_entities.push(entity);
                            }
                        }
                    }
                },
            );
            // collect entities from parallel queue
            for (view_dest_index, view_dest) in visible_entities
                .entities
                .get_mut(view)
                .unwrap()
                .iter_mut()
                .enumerate()
                .filter(|(cascade, _)| !keep[*cascade])
            {
                view_dest.entities.clear();
                for thread_entity_queue in view_visible_entities_queue.iter_mut() {
                    view_dest
                        .entities
                        .append(&mut thread_entity_queue[view_dest_index]);
                }
                view_dest.shrink();
                view_dest.entities.sort_unstable();
            }
        }
        reuse.cascades.insert(light_entity, views);
    }

    // Defer marking view visibility so this system can run in parallel with check_point_light_mesh_visibility
    // TODO: use resource to avoid unnecessary memory alloc
    let mut defer_queue = mem::take(defer_visible_entities_queue.deref_mut());
    let kept_bits = kept_any.then(|| reuse.bits.clone());
    commands.queue(move |world: &mut World| {
        // The meshes of kept cascades, in one pass.
        if let Some(bits) = kept_bits {
            let mut query = world.query_filtered::<(Entity, &mut ViewVisibility), (
                Without<NotShadowCaster>,
                Without<DirectionalLight>,
                Without<NoCpuCulling>,
                With<Mesh3d>,
            )>();
            for (entity, mut view_visibility) in query.iter_mut(world) {
                let i = entity.index_u32() as usize;
                if bits.get(i / 64).is_some_and(|word| word & (1 << (i % 64)) != 0) {
                    view_visibility.set_visible();
                }
            }
        }
        let mut query = world.query::<&mut ViewVisibility>();
        for entities in defer_queue.iter_mut() {
            let mut iter = query.iter_many_mut(world, entities.iter()).matched();
            while let Some(mut view_visibility) = iter.fetch_next() {
                view_visibility.set_visible();
            }
        }
    });
}

/// On a [`PointLight`] or [`SpotLight`]: its shadow views choose each mesh's [`VisibilityRange`] (LOD level) by the
/// mesh's distance from the light, not from the [`ShadowLodOrigin`] (by default the camera).
///
/// A static light then keeps the same LOD levels in its shadow maps however the camera moves, so its maps can be
/// cached (see `ShadowMapCaching`); with camera-chosen levels every LOD switch in the light's range changes what it
/// draws. A cube shadow face of `n` texels covers 90 degrees, so a LOD chosen for a camera's pixel at a given
/// distance is usually finer than the shadow map can show at the same distance from the light.
#[derive(Component, Clone, Copy, Debug, Default, Reflect)]
#[reflect(Component, Default, Debug, Clone)]
pub struct ShadowLodFromLight;

/// A directional cascade's frustum planes and LOD origin (`CascadeSnap`).
type CascadeKey = ([Vec4; 6], Option<Vec3A>);

/// What [`check_dir_light_mesh_visibility`] keeps between runs: per light and view, each cascade's frustum and LOD
/// origin. A cascade whose frustum and origin did not change (a [`CascadeSnap`] cascade while the camera stays in its
/// grid cell), with no caster changed, keeps its visible meshes: they are only marked visible again. A cascade whose
/// LOD levels follow the camera (no snapped origin) is kept only when no caster has a [`VisibilityRange`].
#[derive(Default)]
pub struct CascadeVisibilityReuse {
    cascades: EntityHashMap<EntityHashMap<Vec<CascadeKey>>>,
    /// The casters visible to a kept cascade, a bit per entity index.
    bits: Vec<u64>,
}

/// What [`check_point_light_mesh_visibility`] keeps between runs to reuse the visible meshes of unchanged lights.
#[derive(Default)]
pub struct ShadowVisibilityReuse {
    /// The lights whose visible meshes were computed or kept on the previous run.
    lights: EntityHashSet,
    /// The casters visible to a kept light, a bit per entity index.
    bits: Vec<u64>,
}

/// Whether any shadow caster changed since the previous run of the system that holds it: a caster added or removed,
/// or its transform, visibility, bounds, render layers or visibility range changed. For the shadow visibility systems
/// to keep what they found on the previous run.
#[derive(SystemParam)]
pub struct ShadowCasterChanges<'w, 's> {
    changed: Query<
        'w,
        's,
        (),
        (
            With<Mesh3d>,
            Or<(
                Changed<GlobalTransform>,
                Changed<InheritedVisibility>,
                Changed<Aabb>,
                Changed<VisibilityRange>,
                Changed<RenderLayers>,
                Added<NoFrustumCulling>,
                Added<NotShadowCaster>,
                Added<NoCpuCulling>,
                Added<Mesh3d>,
            )>,
        ),
    >,
    casters: Query<
        'w,
        's,
        (),
        (
            Without<NotShadowCaster>,
            Without<DirectionalLight>,
            Without<NoCpuCulling>,
            With<Mesh3d>,
        ),
    >,
    /// Casters with a [`VisibilityRange`]: their LOD level may depend on the camera.
    ranged: Query<'w, 's, (), (With<Mesh3d>, With<VisibilityRange>, Without<NotShadowCaster>)>,
    /// The same without an [`Aabb`] (directional cascades then fall back to the camera's ranges).
    ranged_unbounded: Query<
        'w,
        's,
        (),
        (
            With<Mesh3d>,
            With<VisibilityRange>,
            Without<NotShadowCaster>,
            Without<Aabb>,
        ),
    >,
    removed: (
        RemovedComponents<'w, 's, Mesh3d>,
        RemovedComponents<'w, 's, NotShadowCaster>,
        RemovedComponents<'w, 's, NoCpuCulling>,
        RemovedComponents<'w, 's, RenderLayers>,
        RemovedComponents<'w, 's, Aabb>,
        RemovedComponents<'w, 's, VisibilityRange>,
        RemovedComponents<'w, 's, NoFrustumCulling>,
        RemovedComponents<'w, 's, ShadowLodFromLight>,
    ),
    count: Local<'s, usize>,
}

impl ShadowCasterChanges<'_, '_> {
    /// Whether a caster changed since the previous call (one call per run). Always true with
    /// `BEVY_NO_SHADOW_VIS_REUSE` set, for A/B measurements.
    fn any(&mut self) -> bool {
        let r = &mut self.removed;
        let removed = !(r.0.is_empty()
            && r.1.is_empty()
            && r.2.is_empty()
            && r.3.is_empty()
            && r.4.is_empty()
            && r.5.is_empty()
            && r.6.is_empty()
            && r.7.is_empty());
        r.0.clear();
        r.1.clear();
        r.2.clear();
        r.3.clear();
        r.4.clear();
        r.5.clear();
        r.6.clear();
        r.7.clear();
        let count = self.casters.iter().len();
        let changed = removed || count != *self.count || !self.changed.is_empty();
        *self.count = count;
        changed || std::env::var_os("BEVY_NO_SHADOW_VIS_REUSE").is_some()
    }
}

/// Updates the visibility for [`PointLight`]s and [`SpotLight`]s so that shadow
/// map rendering can work.
///
/// This only processes entities without [`NoCpuCulling`]. Entities with
/// [`NoCpuCulling`] receive no view-specific processing in the main world.
///
/// A light that was processed on the previous run keeps its visible meshes when neither it nor any shadow caster
/// changed since (transform, visibility, bounds, render layers, visibility range, caster set), and the meshes'
/// visibility ranges do not depend on the camera (the light has [`ShadowLodFromLight`], or no caster has a
/// [`VisibilityRange`]): its meshes are only marked visible again, and its visible-entity lists are left untouched
/// (so they are not extracted again either). `BEVY_NO_SHADOW_VIS_REUSE` turns this off, for A/B measurements.
pub fn check_point_light_mesh_visibility(
    visible_point_lights: Query<&VisibleEntities>,
    mut point_lights: Query<(
        &PointLight,
        &GlobalTransform,
        &CubemapFrusta,
        &mut CubemapVisibleEntities,
        Option<&RenderLayers>,
        Has<ShadowLodFromLight>,
    )>,
    mut spot_lights: Query<(
        &SpotLight,
        &GlobalTransform,
        &Frustum,
        &mut VisibleMeshEntities,
        Option<&RenderLayers>,
        Has<ShadowLodFromLight>,
    )>,
    mut visible_entity_query: Query<
        (
            Entity,
            &InheritedVisibility,
            &mut ViewVisibility,
            Option<&RenderLayers>,
            Option<&Aabb>,
            Option<&GlobalTransform>,
            Option<&VisibilityRange>,
            Has<NoFrustumCulling>,
        ),
        (
            Without<NotShadowCaster>,
            Without<DirectionalLight>,
            Without<NoCpuCulling>,
            With<Mesh3d>,
        ),
    >,
    mut camera_query: Query<(Entity, &RenderTarget), With<Camera>>,
    mut shadow_lod_origin_query: Query<Entity, With<ShadowLodOrigin>>,
    mut point_and_spot_light_query: Query<Entity, Or<(With<PointLight>, With<SpotLight>)>>,
    visible_entity_ranges: Option<Res<VisibleEntityRanges>>,
    mut cubemap_visible_entities_queue: Local<Parallel<[Vec<Entity>; 6]>>,
    mut spot_visible_entities_queue: Local<Parallel<Vec<Entity>>>,
    mut checked_lights: Local<EntityHashSet>,
    changed_lights: Query<
        (),
        Or<(
            Changed<PointLight>,
            Changed<SpotLight>,
            Changed<GlobalTransform>,
            Changed<RenderLayers>,
            Changed<CubemapFrusta>,
            Changed<Frustum>,
            Added<ShadowLodFromLight>,
        )>,
    >,
    mut caster_changes: ShadowCasterChanges,
    mut reuse: Local<ShadowVisibilityReuse>,
) {
    checked_lights.clear();

    // Whether anything that decides a light's visible meshes changed since the previous run, for any light.
    let casters_changed = caster_changes.any();
    let ranges_from_camera = !caster_changes.ranged.is_empty();
    let previous_lights = mem::take(&mut reuse.lights);
    let mut kept_any = false;
    reuse.bits.clear();

    let shadow_lod_origin = get_shadow_lod_origin(
        camera_query.transmute_lens_filtered(),
        shadow_lod_origin_query.transmute_lens_filtered(),
        point_and_spot_light_query.transmute_lens_filtered(),
    );

    let visible_entity_ranges = visible_entity_ranges.as_deref();
    for visible_lights in &visible_point_lights {
        for &light_entity in visible_lights.get(TypeId::of::<ClusterVisibilityClass>()) {
            if !checked_lights.insert(light_entity) {
                continue;
            }

            // Point lights
            if let Ok((
                point_light,
                transform,
                cubemap_frusta,
                mut cubemap_visible_entities,
                maybe_view_mask,
                lod_from_light,
            )) = point_lights.get_mut(light_entity)
            {
                // NOTE: If shadow mapping is disabled for the light then it must have no visible entities
                if !point_light.shadow_maps_enabled {
                    continue;
                }
                reuse.lights.insert(light_entity);
                if !casters_changed
                    && (lod_from_light || !ranges_from_camera)
                    && previous_lights.contains(&light_entity)
                    && !changed_lights.contains(light_entity)
                {
                    for visible in cubemap_visible_entities.iter() {
                        mark_entities(&mut reuse.bits, &visible.entities);
                    }
                    kept_any = true;
                    continue;
                }

                let view_mask = maybe_view_mask.unwrap_or_default();
                let light_sphere = Sphere {
                    center: Vec3A::from(transform.translation()),
                    radius: point_light.range,
                };

                visible_entity_query.par_iter_mut().for_each_init(
                    || cubemap_visible_entities_queue.borrow_local_mut(),
                    |cubemap_visible_entities_local_queue,
                     (
                        entity,
                        inherited_visibility,
                        mut view_visibility,
                        maybe_entity_mask,
                        maybe_aabb,
                        maybe_transform,
                        maybe_range,
                        has_no_frustum_culling,
                    )| {
                        if !inherited_visibility.get() {
                            return;
                        }
                        let entity_mask = maybe_entity_mask.unwrap_or_default();
                        if !view_mask.intersects(entity_mask) {
                            return;
                        }
                        // Check visibility ranges: from the light (`ShadowLodFromLight`) or the LOD origin.
                        if let Some(range) = maybe_range {
                            let culled = if lod_from_light {
                                let position = match (range.use_aabb, maybe_aabb, maybe_transform) {
                                    (true, Some(aabb), Some(t)) => {
                                        t.affine().transform_point3a(aabb.center)
                                    }
                                    (_, _, Some(t)) => t.translation_vec3a(),
                                    _ => light_sphere.center,
                                };
                                range.is_culled(position.distance(light_sphere.center))
                            } else {
                                visible_entity_ranges.is_some_and(|visible_entity_ranges| {
                                    shadow_lod_origin.is_none_or(|shadow_lod_origin| {
                                        !visible_entity_ranges
                                            .entity_is_in_range_of_view(entity, shadow_lod_origin)
                                    })
                                })
                            };
                            if culled {
                                return;
                            }
                        }

                        // If we have an aabb and transform, do frustum culling
                        if let (Some(aabb), Some(transform)) = (maybe_aabb, maybe_transform) {
                            let model_to_world = transform.affine();
                            // Do a cheap sphere vs obb test to prune out most meshes outside the sphere of the light
                            if !has_no_frustum_culling
                                && !light_sphere.intersects_obb(aabb, &model_to_world)
                            {
                                return;
                            }

                            for (frustum, visible_entities) in cubemap_frusta
                                .iter()
                                .zip(cubemap_visible_entities_local_queue.iter_mut())
                            {
                                if has_no_frustum_culling
                                    || frustum.intersects_obb(aabb, &model_to_world, true, true)
                                {
                                    view_visibility.set_visible();
                                    visible_entities.push(entity);
                                }
                            }
                        } else {
                            view_visibility.set_visible();
                            for visible_entities in cubemap_visible_entities_local_queue.iter_mut()
                            {
                                visible_entities.push(entity);
                            }
                        }
                    },
                );

                // Collect the entities from each parallel queue.
                for (view_dest_index, view_dest) in cubemap_visible_entities.iter_mut().enumerate()
                {
                    view_dest.entities.clear();
                    for thread_entity_queue in cubemap_visible_entities_queue.iter_mut() {
                        view_dest
                            .entities
                            .append(&mut thread_entity_queue[view_dest_index]);
                    }
                    view_dest.shrink();
                    view_dest.entities.sort_unstable();
                }
            }

            // Spot lights
            if let Ok((
                point_light,
                transform,
                frustum,
                mut visible_entities,
                maybe_view_mask,
                lod_from_light,
            )) = spot_lights.get_mut(light_entity)
            {
                // NOTE: If shadow mapping is disabled for the light then it must have no visible entities
                if !point_light.shadow_maps_enabled {
                    continue;
                }
                reuse.lights.insert(light_entity);
                if !casters_changed
                    && (lod_from_light || !ranges_from_camera)
                    && previous_lights.contains(&light_entity)
                    && !changed_lights.contains(light_entity)
                {
                    mark_entities(&mut reuse.bits, &visible_entities.entities);
                    kept_any = true;
                    continue;
                }

                let view_mask = maybe_view_mask.unwrap_or_default();
                let light_sphere = Sphere {
                    center: Vec3A::from(transform.translation()),
                    radius: point_light.range,
                };

                visible_entity_query.par_iter_mut().for_each_init(
                    || spot_visible_entities_queue.borrow_local_mut(),
                    |spot_visible_entities_local_queue,
                     (
                        entity,
                        inherited_visibility,
                        mut view_visibility,
                        maybe_entity_mask,
                        maybe_aabb,
                        maybe_transform,
                        maybe_range,
                        has_no_frustum_culling,
                    )| {
                        if !inherited_visibility.get() {
                            return;
                        }

                        let entity_mask = maybe_entity_mask.unwrap_or_default();
                        if !view_mask.intersects(entity_mask) {
                            return;
                        }
                        // Check visibility ranges: from the light (`ShadowLodFromLight`) or the LOD origin.
                        if let Some(range) = maybe_range {
                            let culled = if lod_from_light {
                                let position = match (range.use_aabb, maybe_aabb, maybe_transform) {
                                    (true, Some(aabb), Some(t)) => {
                                        t.affine().transform_point3a(aabb.center)
                                    }
                                    (_, _, Some(t)) => t.translation_vec3a(),
                                    _ => light_sphere.center,
                                };
                                range.is_culled(position.distance(light_sphere.center))
                            } else {
                                visible_entity_ranges.is_some_and(|visible_entity_ranges| {
                                    shadow_lod_origin.is_none_or(|shadow_lod_origin| {
                                        !visible_entity_ranges
                                            .entity_is_in_range_of_view(entity, shadow_lod_origin)
                                    })
                                })
                            };
                            if culled {
                                return;
                            }
                        }

                        if let (Some(aabb), Some(transform)) = (maybe_aabb, maybe_transform) {
                            let model_to_world = transform.affine();
                            // Do a cheap sphere vs obb test to prune out most meshes outside the sphere of the light
                            if !has_no_frustum_culling
                                && !light_sphere.intersects_obb(aabb, &model_to_world)
                            {
                                return;
                            }

                            if has_no_frustum_culling
                                || frustum.intersects_obb(aabb, &model_to_world, true, true)
                            {
                                view_visibility.set_visible();
                                spot_visible_entities_local_queue.push(entity);
                            }
                        } else {
                            view_visibility.set_visible();
                            spot_visible_entities_local_queue.push(entity);
                        }
                    },
                );

                visible_entities.entities.clear();
                for thread_entity_queue in spot_visible_entities_queue.iter_mut() {
                    visible_entities.entities.append(thread_entity_queue);
                }
                visible_entities.shrink();
                visible_entities.entities.sort_unstable();
            }
        }
    }

    // The meshes of kept lights are visible again this frame.
    if kept_any {
        let bits = &reuse.bits;
        visible_entity_query
            .par_iter_mut()
            .for_each(|(entity, _, mut view_visibility, ..)| {
                let i = entity.index_u32() as usize;
                if bits.get(i / 64).is_some_and(|word| word & (1 << (i % 64)) != 0) {
                    view_visibility.set_visible();
                }
            });
    }
}

/// Sets the bits of `entities` (by entity index) in `bits`.
fn mark_entities(bits: &mut Vec<u64>, entities: &[Entity]) {
    for entity in entities {
        let i = entity.index_u32() as usize;
        if bits.len() <= i / 64 {
            bits.resize(i / 64 + 1, 0);
        }
        bits[i / 64] |= 1 << (i % 64);
    }
}

/// Determines the LOD origin for spot and point light shadow maps.
///
/// The selection priority is, from highest to lowest:
///
/// 1. An entity explicitly marked with the [`ShadowLodOrigin`] component.
///
/// 2. A camera that renders to a window.
///
/// 3. Any camera.
pub fn get_shadow_lod_origin(
    mut camera_query: QueryLens<(Entity, &RenderTarget), With<Camera>>,
    mut shadow_lod_origin_query: QueryLens<Entity, With<ShadowLodOrigin>>,
    mut lights_query: QueryLens<Entity, Or<(With<PointLight>, With<SpotLight>)>>,
) -> Option<Entity> {
    let (camera_query, shadow_lod_origin_query) =
        (camera_query.query(), shadow_lod_origin_query.query());

    let mut entities: SmallVec<[Entity; 4]> = smallvec![];
    entities.extend(shadow_lod_origin_query.iter());
    if let Some(lod_origin) = entities.iter().min() {
        return Some(*lod_origin);
    }

    entities.extend(
        camera_query
            .iter()
            .filter_map(|(main_entity, render_target)| match *render_target {
                RenderTarget::Window(_) => Some(main_entity),
                _ => None,
            }),
    );
    if let Some(lod_origin) = entities.iter().min() {
        return Some(*lod_origin);
    };

    entities.extend(camera_query.iter().map(|(main_entity, _)| main_entity));
    if let Some(lod_origin) = entities.iter().min() {
        if !lights_query.query().is_empty() {
            warn_once!(
                "Point lights and/or spot lights are present, but no entity has \
                 `ShadowLodOrigin`, and no camera that renders to the window has been found. \
                 Consider using the `ShadowLodOrigin` component to set a LOD origin."
            );
        }

        return Some(*lod_origin);
    };

    None
}
