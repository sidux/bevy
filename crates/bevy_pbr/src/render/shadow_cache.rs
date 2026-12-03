//! Shadow map caching for point and spot lights.
//!
//! A point or spot light's shadow map only depends on the light and on the shadow casters within its range. When
//! none of them changed, the map from the previous frame is still correct, so its shadow pass can be skipped (no
//! clear, no draw). Directional lights are not cached: their cascades follow the camera.
//!
//! In the main world, [`update_shadow_map_cache_state`] counts, for each shadowed point and spot light, the frames in
//! which nothing that affects its map changed: the light itself (transform, parameters), the set of meshes visible to
//! it, the transform, mesh or visibility of any of those meshes, or any mesh asset (a mesh may be re-uploaded). A
//! light becomes cacheable once that count reaches [`ShadowMapCaching::settle_frames`]. No map is reused while a
//! render pipeline is still compiling (a caster whose pipeline is not ready is not drawn), so that a map is never
//! frozen while some of its casters are still missing.
//!
//! In the render world, a light view gets [`CachedShadowView`] when its light is cacheable and its map still lives in
//! the same texture layer as in the previous frame; the shadow passes skip such views.
//!
//! Directional light cascades kept for this frame by [`bevy_light::StaggeredCascades`] are skipped the same way, and
//! so are the cascades of a light with [`bevy_light::CascadeSnap`] whose matrices, visible meshes and casters did not
//! change for `settle_frames` frames (tracked per camera and cascade in [`CascadeCacheState`]).

use bevy_asset::AssetEvent;
use bevy_camera::visibility::{
    CascadesVisibleEntities, CubemapVisibleEntities, InheritedVisibility, VisibleMeshEntities,
};
use bevy_ecs::{
    component::Component,
    entity::{Entity, EntityHashMap, EntityHashSet},
    message::MessageReader,
    query::{Changed, Has, Or, With},
    resource::Resource,
    system::{Commands, Local, Query, Res},
};
use bevy_light::{
    CascadeSnap, Cascades, DirectionalLight, PointLight, SpotLight, StaggeredCascadesState,
};
use bevy_math::Mat4;
use bevy_mesh::{Mesh, Mesh3d};
use bevy_render::{sync_world::RenderEntity, Extract};
use bevy_transform::components::GlobalTransform;
use core::hash::{BuildHasher, Hash, Hasher};

use crate::{GlobalClusterableObjectMeta, LightEntity, ShadowView, ViewShadowBindings};

/// Configures shadow map caching for point and spot lights (a main-world resource).
#[derive(Resource, Clone, Copy, Debug)]
pub struct ShadowMapCaching {
    /// Whether unchanged point and spot light shadow maps are reused instead of rendered again.
    pub enabled: bool,
    /// How many frames without a change a light waits before its map is reused.
    pub settle_frames: u32,
    /// The same for the cascades of a [`CascadeSnap`] directional light: frames with the same matrices, visible
    /// meshes and casters before the cascade's map is reused. 1 reuses the map drawn on the frame the cascade moved:
    /// each snap-cell crossing then redraws a cascade once, not `settle_frames` times (standard tier +24% over 8,
    /// images within TAA noise).
    pub cascade_settle_frames: u32,
}

impl Default for ShadowMapCaching {
    fn default() -> Self {
        // (`BEVY_NO_SHADOW_CACHE` turns it off without code changes, for A/B measurements.)
        Self {
            enabled: std::env::var_os("BEVY_NO_SHADOW_CACHE").is_none(),
            settle_frames: std::env::var("BEVY_SHADOW_CACHE_SETTLE")
                .ok()
                .and_then(|v| v.parse().ok())
                .unwrap_or(8),
            cascade_settle_frames: std::env::var("BEVY_CASCADE_SETTLE")
                .ok()
                .and_then(|v| v.parse().ok())
                .unwrap_or(1),
        }
    }
}

/// Per-light caching state, kept on point and spot lights with shadows (main world).
#[derive(Component, Default, Clone, Copy, Debug)]
pub struct ShadowMapCacheState {
    /// Consecutive frames in which nothing that affects the light's shadow map changed.
    pub quiet_frames: u32,
    /// A hash of the meshes visible to the light, to notice when that set changes.
    visible_hash: u64,
}

/// Per-cascade caching state of a directional light with [`CascadeSnap`] (main world): for each camera, each
/// cascade's matrices, visible-mesh hash and quiet frames; `cacheable` has bit `i` set when cascade `i` can keep its
/// map for every camera.
#[derive(Component, Default, Clone, Debug)]
pub struct CascadeCacheState {
    views: EntityHashMap<Vec<(Mat4, u64, u32)>>,
    /// Cascades whose map is reused this frame (bit `i`: cascade `i`).
    pub cacheable: u32,
}

/// Marks, in the render world, a light whose shadow map from the previous frame can be reused.
#[derive(Component, Clone, Copy, Debug)]
pub struct ShadowMapCacheable;

/// Marks a light view whose shadow pass is skipped this frame: its map is unchanged.
#[derive(Component, Clone, Copy, Debug)]
pub struct CachedShadowView;

/// The meshes visible to a light: a spot light's, or the union of a point light's six cube faces.
fn visible_sets<'a>(
    spot: Option<&'a VisibleMeshEntities>,
    cube: Option<&'a CubemapVisibleEntities>,
) -> impl Iterator<Item = &'a VisibleMeshEntities> {
    spot.into_iter()
        .chain(cube.into_iter().flat_map(CubemapVisibleEntities::iter))
}

fn visible_hash<'a>(sets: impl Iterator<Item = &'a VisibleMeshEntities>) -> u64 {
    let mut hasher = bevy_platform::hash::FixedHasher.build_hasher();
    for visible in sets {
        visible.entities.len().hash(&mut hasher);
        for entity in &visible.entities {
            entity.hash(&mut hasher);
        }
    }
    hasher.finish()
}

/// Counts, for each shadowed point and spot light, the frames in which its shadow map would not change.
pub fn update_shadow_map_cache_state(
    mut commands: Commands,
    caching: Option<Res<ShadowMapCaching>>,
    mut lights: Query<(
        Entity,
        Option<&PointLight>,
        Option<&SpotLight>,
        Option<&VisibleMeshEntities>,
        Option<&CubemapVisibleEntities>,
        Option<&mut ShadowMapCacheState>,
    )>,
    changed_lights: Query<
        (),
        Or<(
            Changed<PointLight>,
            Changed<SpotLight>,
            Changed<GlobalTransform>,
        )>,
    >,
    changed_meshes: Query<
        Entity,
        (
            With<Mesh3d>,
            Or<(
                Changed<GlobalTransform>,
                Changed<Mesh3d>,
                Changed<InheritedVisibility>,
            )>,
        ),
    >,
    mut mesh_events: MessageReader<AssetEvent<Mesh>>,
    mut changed: Local<EntityHashSet>,
    mut snapped_lights: Query<
        (
            Entity,
            &DirectionalLight,
            &Cascades,
            &CascadesVisibleEntities,
            Option<&mut CascadeCacheState>,
        ),
        With<CascadeSnap>,
    >,
    changed_directional: Query<(), Or<(Changed<DirectionalLight>, Changed<GlobalTransform>)>>,
) {
    let caching = caching.map(|c| *c).unwrap_or_default();
    // A mesh asset that was added, modified or (re)loaded may change any caster: every light starts over.
    let debug = std::env::var_os("BEVY_SHADOW_CACHE_DEBUG").is_some();
    let meshes_changed = mesh_events.read().fold(false, |any, event| {
        if debug && !matches!(event, AssetEvent::Unused { .. }) {
            bevy_log::info!("shadow cache: mesh event {event:?}");
        }
        any || !matches!(event, AssetEvent::Unused { .. })
    });
    changed.clear();
    changed.extend(changed_meshes.iter());

    for (entity, point, spot, visible, cube, state) in &mut lights {
        let shadows = point.is_some_and(|p| p.shadow_maps_enabled)
            || spot.is_some_and(|s| s.shadow_maps_enabled);
        if !shadows || !caching.enabled {
            if state.is_some() {
                commands.entity(entity).remove::<ShadowMapCacheState>();
            }
            continue;
        }
        let hash = visible_hash(visible_sets(visible, cube));
        let reasons = [
            meshes_changed,
            changed_lights.get(entity).is_ok(),
            state.as_ref().is_none_or(|s| s.visible_hash != hash),
            visible_sets(visible, cube).any(|v| v.entities.iter().any(|e| changed.contains(e))),
        ];
        let dirty = reasons.iter().any(|r| *r);
        if dirty && std::env::var_os("BEVY_SHADOW_CACHE_DEBUG").is_some() {
            bevy_log::info!(
                "shadow cache: {entity} dirty (mesh assets, light, visible set, casters) = {reasons:?}, {} visible",
                visible_sets(visible, cube).map(|v| v.entities.len()).sum::<usize>()
            );
        }
        match state {
            Some(mut state) => {
                state.quiet_frames = if dirty {
                    0
                } else {
                    state.quiet_frames.saturating_add(1)
                };
                state.visible_hash = hash;
            }
            None => {
                commands.entity(entity).insert(ShadowMapCacheState {
                    quiet_frames: 0,
                    visible_hash: hash,
                });
            }
        }
    }

    // `CascadeSnap` lights: a cascade keeps its map while its matrices, its visible meshes and those meshes stay the
    // same for `cascade_settle_frames` frames.
    for (entity, light, cascades, visible, state) in &mut snapped_lights {
        if !light.shadow_maps_enabled || !caching.enabled {
            if state.is_some() {
                commands.entity(entity).remove::<CascadeCacheState>();
            }
            continue;
        }
        let light_changed = meshes_changed || changed_directional.get(entity).is_ok();
        let settle_frames = caching.cascade_settle_frames.max(1);
        let mut next = CascadeCacheState::default();
        let mut cacheable = u32::MAX;
        for (view, view_cascades) in &cascades.cascades {
            let previous = state.as_ref().and_then(|s| s.views.get(view));
            let view_visible = visible.entities.get(view);
            let entries = view_cascades
                .iter()
                .enumerate()
                .map(|(i, cascade)| {
                    let set = view_visible.and_then(|v| v.get(i));
                    let hash = visible_hash(set.into_iter());
                    let quiet = match previous.and_then(|p| p.get(i)) {
                        Some(&(matrix, previous_hash, quiet))
                            if !light_changed
                                && matrix == cascade.clip_from_world
                                && previous_hash == hash
                                && !set.is_some_and(|v| {
                                    v.entities.iter().any(|e| changed.contains(e))
                                }) =>
                        {
                            quiet.saturating_add(1)
                        }
                        _ => 0,
                    };
                    if quiet < settle_frames && i < 32 {
                        cacheable &= !(1 << i);
                    }
                    (cascade.clip_from_world, hash, quiet)
                })
                .collect();
            next.views.insert(*view, entries);
        }
        next.cacheable = if next.views.is_empty() { 0 } else { cacheable };
        if std::env::var_os("BEVY_SHADOW_CACHE_DEBUG").is_some() {
            bevy_log::info!(
                "shadow cache: cascades of {entity} reused: {:04b}",
                next.cacheable & 0xf
            );
        }
        match state {
            Some(mut state) => *state = next,
            None => {
                commands.entity(entity).insert(next);
            }
        }
    }
}

/// The cascades of a directional light that kept last frame's matrices this frame (bit `i`: cascade `i`), from
/// [`StaggeredCascadesState`] (render world).
#[derive(Component, Clone, Copy, Debug)]
pub struct FrozenCascades(pub u32);

/// Extracts which directional light cascades keep last frame's map this frame.
pub fn extract_frozen_cascades(
    mut commands: Commands,
    lights: Extract<
        Query<
            (
                RenderEntity,
                Option<&StaggeredCascadesState>,
                Option<&CascadeCacheState>,
            ),
            With<DirectionalLight>,
        >,
    >,
) {
    for (render_entity, state, cache) in &lights {
        let Ok(mut entity) = commands.get_entity(render_entity) else {
            continue;
        };
        let frozen = state.map_or(0, |s| s.frozen) | cache.map_or(0, |c| c.cacheable);
        if frozen != 0 {
            entity.insert(FrozenCascades(frozen));
        } else {
            entity.remove::<FrozenCascades>();
        }
    }
}

/// Extracts which lights may reuse their shadow map this frame.
pub fn extract_shadow_map_cacheable(
    mut commands: Commands,
    caching: Extract<Option<Res<ShadowMapCaching>>>,
    lights: Extract<
        Query<
            (RenderEntity, Option<&ShadowMapCacheState>),
            Or<(With<PointLight>, With<SpotLight>)>,
        >,
    >,
) {
    let settle = caching.as_deref().map(|c| c.settle_frames).unwrap_or(8);
    for (render_entity, state) in &lights {
        let Ok(mut entity) = commands.get_entity(render_entity) else {
            continue;
        };
        if state.is_some_and(|s| s.quiet_frames >= settle) {
            entity.insert(ShadowMapCacheable);
        } else {
            entity.remove::<ShadowMapCacheable>();
        }
    }
}

/// Where a light's shadow map lived in the previous frame: the texture and its layer (`mark_cached_shadow_views`).
#[derive(Clone, Copy, PartialEq, Eq)]
pub struct MapSlot {
    texture: Option<bevy_render::render_resource::TextureId>,
    layer: Option<usize>,
}

/// Marks the point and spot light views whose map can be reused: the light is cacheable and its map is still in the
/// same texture and layer as in the previous frame (a reallocated or reshuffled shadow texture is rendered again).
pub fn mark_cached_shadow_views(
    mut commands: Commands,
    views: Query<(Entity, &LightEntity, Has<CachedShadowView>), With<ShadowView>>,
    cacheable: Query<(), With<ShadowMapCacheable>>,
    frozen_cascades: Query<&FrozenCascades>,
    shadow_bindings: Query<&ViewShadowBindings>,
    clusterable: Option<Res<GlobalClusterableObjectMeta>>,
    pipeline_cache: Option<Res<bevy_render::render_resource::PipelineCache>>,
    mut previous: Local<EntityHashMap<MapSlot>>,
    mut seen: Local<EntityHashMap<MapSlot>>,
    mut previous_cascades: Local<EntityHashMap<MapSlot>>,
    mut seen_cascades: Local<EntityHashMap<MapSlot>>,
) {
    let point_texture = shadow_bindings
        .iter()
        .next()
        .map(|b| b.point_light_depth_texture.id());
    let spot_texture = shadow_bindings
        .iter()
        .next()
        .map(|b| b.directional_light_depth_texture.id());
    seen.clear();
    seen_cascades.clear();
    // A pipeline still compiling may belong to a shadow caster that was not drawn: reuse nothing, render every map.
    let compiling = pipeline_cache
        .as_deref()
        .is_some_and(|cache| cache.waiting_pipelines().next().is_some());
    let mark = |commands: &mut Commands, view: Entity, reuse: bool, was_cached: bool| {
        if reuse && !was_cached {
            commands.entity(view).insert(CachedShadowView);
        } else if !reuse && was_cached {
            commands.entity(view).remove::<CachedShadowView>();
        }
    };
    let cascade_views = views
        .iter()
        .filter(|(_, light, _)| matches!(light, LightEntity::Directional { .. }))
        .count();
    for (view, light, was_cached) in &views {
        let (light_entity, texture) = match *light {
            LightEntity::Point { light_entity, .. } => (light_entity, point_texture),
            LightEntity::Spot { light_entity } => (light_entity, spot_texture),
            LightEntity::Directional {
                light_entity,
                cascade_index,
            } => {
                // Cascade views persist from frame to frame: a view whose cascade kept its matrices reuses its map,
                // if the shadow texture and the set of cascade views (hence the layers) are the same as last frame.
                let slot = MapSlot {
                    texture: spot_texture,
                    layer: Some(cascade_views),
                };
                seen_cascades.insert(view, slot);
                let reuse = !compiling
                    && frozen_cascades
                        .get(light_entity)
                        .is_ok_and(|f| f.0 & (1 << cascade_index) != 0)
                    && slot.texture.is_some()
                    && previous_cascades.get(&view) == Some(&slot);
                mark(&mut commands, view, reuse, was_cached);
                continue;
            }
        };
        let slot = MapSlot {
            texture,
            layer: clusterable
                .as_deref()
                .and_then(|c| c.entity_to_index.get(&light_entity).copied()),
        };
        seen.insert(light_entity, slot);
        let reuse = !compiling
            && cacheable.get(light_entity).is_ok()
            && texture.is_some()
            && previous.get(&light_entity) == Some(&slot);
        mark(&mut commands, view, reuse, was_cached);
    }
    core::mem::swap(&mut *previous_cascades, &mut *seen_cascades);
    if std::env::var_os("BEVY_SHADOW_CACHE_DEBUG").is_some() {
        let mut lights: Vec<_> = seen
            .iter()
            .map(|(e, slot)| {
                (
                    *e,
                    cacheable.get(*e).is_ok(),
                    previous.get(e) == Some(slot),
                    slot.layer,
                )
            })
            .collect();
        lights.sort_by_key(|l| l.0);
        bevy_log::info!("shadow cache (render): (light, cacheable, same slot, layer) {lights:?}");
    }
    core::mem::swap(&mut *previous, &mut *seen);
}
