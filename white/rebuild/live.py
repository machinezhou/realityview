"""Render a causal SR snapshot without a CARLA map, labels or training manifest."""
import numpy as np

from geometry import OPT, Renderer
from rebuild.actors import body_class
from rebuild.reader import VALUES
from rebuild.scene import SurveyRenderer
from scenery import BASE


def fixed_camera():
    angle = np.deg2rad(21)
    c, s = np.cos(angle), np.sin(angle)
    return np.array([[c, 0., s, -8.], [0., 1., 0., 0.],
                     [-s, 0., c, 6.], [0., 0., 0., 1.]])


def static_triangles(parts, now):
    """Input tuples contain time, RT2 class, stable RT3 ID and world vertices in metres."""
    chunks = []
    identities = {}
    for observed, code, key, xyz in parts:
        if not isinstance(observed, (int, np.integer)) or not 0 <= observed <= now:
            raise ValueError('Invalid observation time')
        if not isinstance(code, (int, np.integer)) or not 0 < code < len(VALUES):
            raise ValueError('Unknown geometry must remain empty')
        if not isinstance(key, (int, np.integer)) or not BASE <= key < 65536:
            raise ValueError('Reserved instance ID')
        if identities.setdefault(key, code) != code:
            raise ValueError('Static ID has conflicting classes')
        vertices = np.asarray(xyz, dtype='f4')
        if vertices.ndim != 2 or vertices.shape[1] != 3 or len(vertices) % 3 or not np.isfinite(vertices).all():
            raise ValueError('Expected finite world triangles')
        tag = -(int(code) * 65536 + int(key))
        chunks.append(np.column_stack([vertices, np.full(len(vertices), tag, 'f4')]))
    return (np.vstack(chunks) if chunks else np.empty((0, 4), 'f4')), identities


class DrawList:
    """Replace the entire visible mesh on every observation, including empty lists."""
    def __init__(self, renderer):
        self.buffer = renderer.ctx.buffer(reserve=48, dynamic=True)
        self.vao = renderer.ctx.simple_vertex_array(renderer.program, self.buffer, 'vertex')
        self.count = 0

    def update(self, vertices):
        self.count = len(vertices)
        if self.count:
            self.buffer.orphan(max(self.buffer.size, vertices.nbytes))
            self.buffer.write(vertices)

    def render(self):
        if self.count:
            self.vao.render(vertices=self.count)


def rigid(rotation):
    r = np.asarray(rotation, dtype=float)
    if (r.shape != (3, 3) or not np.isfinite(r).all() or
            not np.allclose(r.T @ r, np.eye(3), atol=1e-4) or np.linalg.det(r) < 0):
        raise ValueError('Expected a proper rotation')


class LiveRenderer(SurveyRenderer):
    """World and local frames are right-handed. Each call takes current actors only."""
    def __init__(self, ego_size):
        # Renderer requires one road record at construction. Replace it before any draw.
        seed = [([[0, 0, 0], [0, 1, 0]], [[1, 0, 0], [1, 1, 0]], ('NONE', 0), ('NONE', 0))]
        Renderer.__init__(self, dict(size=ego_size), seed)
        self.mesh[0] = DrawList(self)
        self.models = {('sedan', tuple(ego_size)): (self.mesh[1], 2)}
        self.time = None
        self.identities = {}

    def close(self):
        self.ctx.release()

    def draw_snapshot(self, sr, surfaces, *, reset=False):
        """Reset at a sequence boundary, calibration change, time gap or track reuse."""
        now = sr['ns']
        if not isinstance(now, (int, np.integer)) or now < 0 or (
                not reset and self.time is not None and now <= self.time):
            raise ValueError('Out-of-order frame')
        pose = np.asarray(sr['ego'], dtype=float)
        if (pose.shape != (4, 4) or not np.isfinite(pose).all() or
                not np.allclose(pose[3], [0, 0, 0, 1])):
            raise ValueError('Invalid ego pose')
        rigid(pose[:3, :3])
        actors = sr['actors']
        if not actors or len({a['track'] for a in actors}) != len(actors):
            raise ValueError('Missing ego or duplicate track')
        prepared = []
        for actor in actors:
            rigid(actor['rotation'])
            bottom = np.asarray(actor['bottom'])
            size = np.asarray(actor['size'])
            if (bottom.shape != (3,) or not np.isfinite(bottom).all() or size.shape != (3,)
                    or not np.isfinite(size).all() or size.min() <= 0):
                raise ValueError('Invalid bottom centre or dimensions')
            prepared.append(dict(actor, track=(actor['track'], body_class(actor))))
        if (body_class(actors[0]) not in ('car', 'sedan', 'suv', 'coupe', 'hatchback', 'van', 'pickup') or
                not np.allclose(actors[0]['bottom'], 0, atol=1e-5) or
                not np.allclose(actors[0]['rotation'], np.eye(3), atol=1e-5)):
            raise ValueError('Expected ego at local origin')
        vertices, identities = static_triangles(surfaces, now)
        if reset or any(self.identities.get(k, v) != v for k, v in identities.items()):
            self.last.clear()
        # Per-observation box estimates can have continuously varying dimensions.
        active = {(body_class(a), tuple(a['size'])) for a in actors}
        self.models = {k: v for k, v in self.models.items() if k in active}
        self.mesh[0].update(vertices)
        arrays = super().draw(dict(sr, actors=prepared), OPT @ np.linalg.inv(pose @ fixed_camera()))
        self.identities, self.time = identities, now
        return arrays
