//! Tangents in one pass over the triangles: a fast alternative to `mikktspace` for meshes built at run time.

use crate::{Indices, Mesh, MeshAccessError, PrimitiveTopology, VertexAttributeValues};
use alloc::{vec, vec::Vec};
use bevy_math::Vec3;
use thiserror::Error;
use wgpu_types::VertexFormat;

/// Failed to generate tangents with [`Mesh::generate_tangents_fast`].
#[derive(Error, Debug)]
pub enum FastTangentsError {
    #[error("cannot generate tangents for {0:?}")]
    UnsupportedTopology(PrimitiveTopology),
    #[error("missing vertex attributes '{0}'")]
    MissingVertexAttribute(&'static str),
    #[error("the '{0}' vertex attribute should have {1:?} format")]
    InvalidVertexAttributeFormat(&'static str, VertexFormat),
    #[error("Mesh access error: {0}")]
    MeshAccessError(#[from] MeshAccessError),
}

impl Mesh {
    /// Generates tangents in one pass over the triangles and sets [`Mesh::ATTRIBUTE_TANGENT`].
    ///
    /// Each triangle's tangent (the direction its UVs run in) is weighted by its area, summed onto its corners and made
    /// perpendicular to the normal there. The fourth component gives the bitangent's direction, as Bevy's shaders read
    /// it (the same convention as [`Mesh::generate_tangents`]).
    ///
    /// On flat and hard-edged geometry (boxes, panels, extrusions, anything with split vertices along its edges) the
    /// result matches `mikktspace`. On smooth curved meshes it can differ slightly, so for imported models with baked
    /// tangent-space normal maps prefer [`Mesh::generate_tangents`]: those maps are baked against `mikktspace`. In
    /// exchange this is many times faster, which matters for meshes built at run time, especially on the web.
    ///
    /// Works with or without indices. Requires a [`PrimitiveTopology::TriangleList`] topology and the
    /// [`Mesh::ATTRIBUTE_POSITION`], [`Mesh::ATTRIBUTE_NORMAL`] and [`Mesh::ATTRIBUTE_UV_0`] attributes. Triangles
    /// whose UVs are degenerate add nothing; a vertex with no tangent at all gets any vector perpendicular to its normal.
    pub fn generate_tangents_fast(&mut self) -> Result<(), FastTangentsError> {
        let tangents = fast_tangents(self)?;
        self.try_insert_attribute(Mesh::ATTRIBUTE_TANGENT, tangents)?;
        Ok(())
    }

    /// Consumes the mesh and returns it with tangents from [`Mesh::generate_tangents_fast`].
    pub fn with_generated_tangents_fast(mut self) -> Result<Mesh, FastTangentsError> {
        self.generate_tangents_fast()?;
        Ok(self)
    }
}

fn fast_tangents(mesh: &Mesh) -> Result<Vec<[f32; 4]>, FastTangentsError> {
    if mesh.primitive_topology() != PrimitiveTopology::TriangleList {
        return Err(FastTangentsError::UnsupportedTopology(
            mesh.primitive_topology(),
        ));
    }
    let get = |a: crate::MeshVertexAttribute| match mesh.try_attribute_option(a.id)? {
        Some(v) => Ok(v),
        None => Err(FastTangentsError::MissingVertexAttribute(a.name)),
    };
    let VertexAttributeValues::Float32x3(pos) = get(Mesh::ATTRIBUTE_POSITION)? else {
        return Err(FastTangentsError::InvalidVertexAttributeFormat(
            Mesh::ATTRIBUTE_POSITION.name,
            VertexFormat::Float32x3,
        ));
    };
    let VertexAttributeValues::Float32x3(nor) = get(Mesh::ATTRIBUTE_NORMAL)? else {
        return Err(FastTangentsError::InvalidVertexAttributeFormat(
            Mesh::ATTRIBUTE_NORMAL.name,
            VertexFormat::Float32x3,
        ));
    };
    let VertexAttributeValues::Float32x2(uv) = get(Mesh::ATTRIBUTE_UV_0)? else {
        return Err(FastTangentsError::InvalidVertexAttributeFormat(
            Mesh::ATTRIBUTE_UV_0.name,
            VertexFormat::Float32x2,
        ));
    };
    let n = pos.len();
    let (mut tan, mut bit) = (vec![Vec3::ZERO; n], vec![Vec3::ZERO; n]);
    let mut tri = |a: usize, b: usize, c: usize| {
        if a >= n
            || b >= n
            || c >= n
            || a >= nor.len()
            || b >= nor.len()
            || c >= nor.len()
            || a >= uv.len()
            || b >= uv.len()
            || c >= uv.len()
        {
            return;
        }
        let (e1, e2) = (
            Vec3::from(pos[b]) - Vec3::from(pos[a]),
            Vec3::from(pos[c]) - Vec3::from(pos[a]),
        );
        let (u1, v1, u2, v2) = (
            uv[b][0] - uv[a][0],
            uv[b][1] - uv[a][1],
            uv[c][0] - uv[a][0],
            uv[c][1] - uv[a][1],
        );
        let det = u1 * v2 - u2 * v1;
        if det.abs() < 1e-20 {
            return;
        }
        let area = e1.cross(e2).length();
        let t = ((e1 * v2 - e2 * v1) / det).normalize_or_zero() * area;
        let b2 = ((e2 * u1 - e1 * u2) / det).normalize_or_zero() * area;
        for i in [a, b, c] {
            tan[i] += t;
            bit[i] += b2;
        }
    };
    match mesh.try_indices_option()? {
        Some(Indices::U16(ix)) => ix
            .as_chunks::<3>()
            .0
            .iter()
            .for_each(|f| tri(f[0] as usize, f[1] as usize, f[2] as usize)),
        Some(Indices::U32(ix)) => ix
            .as_chunks::<3>()
            .0
            .iter()
            .for_each(|f| tri(f[0] as usize, f[1] as usize, f[2] as usize)),
        None => (0..n / 3).for_each(|f| tri(f * 3, f * 3 + 1, f * 3 + 2)),
    }
    Ok((0..n)
        .map(|i| {
            let nn = nor.get(i).map(|v| Vec3::from(*v)).unwrap_or(Vec3::Y);
            let t = (tan[i] - nn * nn.dot(tan[i]))
                .try_normalize()
                .unwrap_or_else(|| nn.any_orthonormal_vector());
            // Bevy's bitangent is `w * cross(N, T)` and runs against the image's v, which goes down the picture
            let w = if nn.cross(t).dot(bit[i]) > 0.0 {
                -1.0
            } else {
                1.0
            };
            [t.x, t.y, t.z, w]
        })
        .collect())
}

#[cfg(all(test, feature = "bevy_mikktspace"))]
mod tests {
    use crate::{Mesh, MeshBuilder, Meshable, VertexAttributeValues};
    use bevy_math::Vec3;
    use bevy_shape::{Cuboid, Cylinder, Plane3d, Sphere};

    /// The share of vertices whose tangent agrees with `mikktspace`'s (within about 8°, the same handedness).
    fn agree(mut mesh: Mesh) -> f32 {
        let ours = super::fast_tangents(&mesh).unwrap();
        mesh.generate_tangents().unwrap();
        let Some(VertexAttributeValues::Float32x4(theirs)) =
            mesh.attribute(Mesh::ATTRIBUTE_TANGENT)
        else {
            panic!("no tangents")
        };
        let same = ours
            .iter()
            .zip(theirs)
            .filter(|(a, b)| {
                Vec3::new(a[0], a[1], a[2]).dot(Vec3::new(b[0], b[1], b[2]).normalize_or_zero())
                    > 0.99
                    && a[3] == b[3]
            })
            .count();
        same as f32 / ours.len() as f32
    }

    #[test]
    fn matches_mikktspace() {
        assert_eq!(agree(Cuboid::new(1.0, 2.0, 3.0).mesh().build()), 1.0);
        assert_eq!(
            agree(
                Plane3d::default()
                    .mesh()
                    .size(4.0, 2.0)
                    .subdivisions(3)
                    .build()
            ),
            1.0
        );
        assert_eq!(agree(Cylinder::new(0.5, 2.0).mesh().build()), 1.0);
        // the poles of a sphere have no one answer; everywhere else agrees
        assert!(agree(Sphere::new(1.0).mesh().uv(24, 12)) > 0.9);
        // mirrored UVs turn the handedness over
        let mut m = Plane3d::default().mesh().build();
        let Some(VertexAttributeValues::Float32x2(uv)) = m.attribute_mut(Mesh::ATTRIBUTE_UV_0)
        else {
            panic!()
        };
        uv.iter_mut().for_each(|p| p[0] = 1.0 - p[0]);
        assert_eq!(agree(m), 1.0);
        // no indices: three vertices a triangle
        let mut m = Cuboid::new(1.0, 1.0, 1.0).mesh().build();
        m.duplicate_vertices();
        assert_eq!(agree(m), 1.0);
    }
}
