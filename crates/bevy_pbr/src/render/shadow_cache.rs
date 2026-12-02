//! Shadow map caching for point and spot lights.
//!
//! A point or spot light's shadow map only depends on the light and on the shadow casters within its range. When
//! none of them changed, the map from the previous frame is still correct, so its shadow pass can be skipped (no
//! clear, no draw). Directional lights are not cached: their cascades follow the camera.
//!
//! In the main world, [`update_shadow_map_cache_state`] counts, for each shadowed point and spot light, the frames in
//! which nothing that affects its map changed: the light itself (transform, parameters), the set of meshes visible to
//! it, the transform, mesh or visibility of any of those meshes, or any mesh asset (a mesh may be re-uploaded). A
//! light becomes cacheable once that count reaches [`ShadowMapCaching::settle_frames`]: the delay leaves time for
//! render pipelines that compile asynchronously, so that a map is never frozen while some of its casters are still
//! missing.
//!
//! In the render world, a light view gets [`CachedShadowView`] when its light is cacheable and its map still lives in
//! the same texture layer as in the previous frame; the shadow passes skip such views.

use bevy_asset::AssetEvent;
use bevy_camera::visibility::{InheritedVisibility, VisibleMeshEntities};
use bevy_ecs::{
    component::Component,
    entity::{Entity, EntityHashMap, EntityHashSet},
    message::MessageReader,
    query::{Changed, Has, Or, With},
    resource::Resource,
    system::{Commands, Local, Query, Res},
};
use bevy_light::{PointLight, SpotLight};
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
}

impl Default for ShadowMapCaching {
    fn default() -> Self {
        // (`BEVY_NO_SHADOW_CACHE` turns it off without code changes, for A/B measurements.)
        Self {
            enabled: std::env::var_os("BEVY_NO_SHADOW_CACHE").is_none(),
            settle_frames: std::env::var("BEVY_SHADOW_CACHE_SETTLE")
                .ok()
                .and_then(|v| v.parse().ok())
                .unwrap_or(120),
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

/// Marks, in the render world, a light whose shadow map from the previous frame can be reused.
#[derive(Component, Clone, Copy, Debug)]
pub struct ShadowMapCacheable;

/// Marks a light view whose shadow pass is skipped this frame: its map is unchanged.
#[derive(Component, Clone, Copy, Debug)]
pub struct CachedShadowView;

fn visible_hash(visible: &VisibleMeshEntities) -> u64 {
    let mut hasher = bevy_platform::hash::FixedHasher.build_hasher();
    visible.entities.len().hash(&mut hasher);
    for entity in &visible.entities {
        entity.hash(&mut hasher);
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
        &VisibleMeshEntities,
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
) {
    let caching = caching.map(|c| *c).unwrap_or_default();
    // A mesh asset that was added, modified or (re)loaded may change any caster: every light starts over.
    let meshes_changed = mesh_events
        .read()
        .any(|event| !matches!(event, AssetEvent::Unused { .. }));
    changed.clear();
    changed.extend(changed_meshes.iter());

    for (entity, point, spot, visible, state) in &mut lights {
        let shadows = point.is_some_and(|p| p.shadow_maps_enabled)
            || spot.is_some_and(|s| s.shadow_maps_enabled);
        if !shadows || !caching.enabled {
            if state.is_some() {
                commands.entity(entity).remove::<ShadowMapCacheState>();
            }
            continue;
        }
        let hash = visible_hash(visible);
        let dirty = meshes_changed
            || changed_lights.get(entity).is_ok()
            || state.as_ref().is_none_or(|s| s.visible_hash != hash)
            || visible.entities.iter().any(|e| changed.contains(e));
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
}

/// Extracts which lights may reuse their shadow map this frame.
pub fn extract_shadow_map_cacheable(
    mut commands: Commands,
    caching: Extract<Option<Res<ShadowMapCaching>>>,
    lights: Extract<Query<(RenderEntity, Option<&ShadowMapCacheState>), Or<(With<PointLight>, With<SpotLight>)>>>,
) {
    let settle = caching.as_deref().map(|c| c.settle_frames).unwrap_or(120);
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
    shadow_bindings: Query<&ViewShadowBindings>,
    clusterable: Option<Res<GlobalClusterableObjectMeta>>,
    mut previous: Local<EntityHashMap<MapSlot>>,
    mut seen: Local<EntityHashMap<MapSlot>>,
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
    for (view, light, was_cached) in &views {
        let (light_entity, texture) = match *light {
            LightEntity::Point { light_entity } => (light_entity, point_texture),
            LightEntity::Spot { light_entity } => (light_entity, spot_texture),
            LightEntity::Directional { .. } => continue,
        };
        let slot = MapSlot {
            texture,
            layer: clusterable
                .as_deref()
                .and_then(|c| c.entity_to_index.get(&light_entity).copied()),
        };
        seen.insert(light_entity, slot);
        let reuse = cacheable.get(light_entity).is_ok()
            && texture.is_some()
            && previous.get(&light_entity) == Some(&slot);
        if reuse && !was_cached {
            commands.entity(view).insert(CachedShadowView);
        } else if !reuse && was_cached {
            commands.entity(view).remove::<CachedShadowView>();
        }
    }
    core::mem::swap(&mut *previous, &mut *seen);
}
