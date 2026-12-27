// `oncyber fit --bake`: what a lighter model loses in shape is painted
// back on. Its surface gets one new picture for colour and one for normals
// (and for metal, roughness and glow where it has them), read from the
// original by a ray from every pixel. The triangles then only have to hold
// the outline, so far fewer do, and a model of twenty materials becomes
// one of one.
//
// A sculpture painted by vertex colours needs this most: with fewer
// vertices its paint would have fewer places to be.
import {
    FitProblem,
    floats,
    groupsOf,
    simplify,
    toBudget,
} from "./fitModel.mjs";
import { unwrap } from "./unwrap.mjs";

/** Rays per pixel, each way: 2 is four of them. */
const RAYS = 2;
/** Extensions a baked material can say, or that say nothing of a surface. */
const KNOWN = new Set([
    "EXT_mesh_gpu_instancing",
    "EXT_meshopt_compression",
    "KHR_mesh_quantization",
    "KHR_materials_unlit",
]);
/** How much a layer on another faces the same way (cosine). */
const LAYER = 0.8;
const SKIN_WEIGHT = 0.1;
const MORPH_WEIGHT = 0.5;

const toLinear = Float32Array.from({ length: 256 }, (_, i) => {
    const value = i / 255;
    return value <= 0.04045 ? value / 12.92 : ((value + 0.055) / 1.055) ** 2.4;
});
const toSrgb = (value) =>
    value <= 0.0031308 ? value * 12.92 : 1.055 * value ** (1 / 2.4) - 0.055;
const byte = (value) => Math.max(0, Math.min(255, Math.round(value * 255)));

/** A picture's pixels, read once. */
async function reader() {
    const [{ PNG }, { default: jpeg }] = await Promise.all([
        import("pngjs"),
        import("jpeg-js"),
    ]);
    const known = new Map();
    return {
        PNG,
        read(texture) {
            if (!known.has(texture)) {
                const bytes = Buffer.from(texture.getImage() ?? []);
                const kind = texture.getMimeType();
                let image = null;
                if (kind === "image/png") image = PNG.sync.read(bytes);
                if (kind === "image/jpeg")
                    image = jpeg.decode(bytes, {
                        useTArray: true,
                        maxMemoryUsageInMB: 2048,
                    });
                if (!image)
                    throw new FitProblem(
                        `it has a ${kind} picture, and only PNG and JPEG can be baked: export it again with those`
                    );
                known.set(texture, image);
            }
            return known.get(texture);
        },
    };
}

/** One texture of a material as `(u, v, out)`, four channels from 0 to 1. */
function sampler(texture, info, images, colour) {
    if (!texture) return null;
    const { width, height, data } = images.read(texture);
    const wrap = (mode, at, size) => {
        if (mode === 33071) return Math.max(0, Math.min(size - 1, at));
        const turn = Math.floor(at / size);
        const in_ = at - turn * size;
        return mode === 33648 && turn & 1 ? size - 1 - in_ : in_;
    };
    const [across, down] = [info.getWrapS(), info.getWrapT()];
    return (u, v, out) => {
        const x = u * width - 0.5;
        const y = v * height - 0.5;
        const left = Math.floor(x);
        const top = Math.floor(y);
        out.fill(0);
        for (let j = 0; j < 2; j++)
            for (let i = 0; i < 2; i++) {
                const share =
                    (i ? x - left : 1 - x + left) * (j ? y - top : 1 - y + top);
                const at =
                    (wrap(down, top + j, height) * width +
                        wrap(across, left + i, width)) *
                    4;
                for (let c = 0; c < 4; c++)
                    out[c] +=
                        share *
                        (colour && c < 3
                            ? toLinear[data[at + c]]
                            : data[at + c] / 255);
            }
    };
}

/** What a material says at a point, ready to be asked a million times. */
function surfaceOf(material, primitive, images) {
    const slot = (name) => {
        const texture = material?.[`get${name}Texture`]();
        if (!texture) return null;
        const info = material[`get${name}TextureInfo`]();
        const uv = primitive.getAttribute(`TEXCOORD_${info.getTexCoord()}`);
        if (!uv) return null;
        const colour = name === "BaseColor" || name === "Emissive";
        return {
            uv: floats(uv),
            sample: sampler(texture, info, images, colour),
        };
    };
    const colours = primitive.getAttribute("COLOR_0");
    return {
        factor: material?.getBaseColorFactor() ?? [1, 1, 1, 1],
        base: slot("BaseColor"),
        colours: colours && {
            size: colours.getElementSize(),
            values: floats(colours),
        },
        metal: material?.getMetallicFactor() ?? 1,
        rough: material?.getRoughnessFactor() ?? 1,
        metalRough: slot("MetallicRoughness"),
        shade: slot("Occlusion"),
        shadeStrength: material?.getOcclusionStrength() ?? 1,
        glow: material?.getEmissiveFactor() ?? [0, 0, 0],
        glowing: slot("Emissive"),
        bumps: slot("Normal"),
        bump: material?.getNormalScale() ?? 1,
    };
}

/** Why a primitive can't be baked, or null. */
function unbakeable(primitive, core, images) {
    if (primitive.getMode() !== core.Primitive.Mode.TRIANGLES) return "lines";
    if (!primitive.getAttribute("POSITION")?.getCount()) return "empty";
    const material = primitive.getMaterial();
    if (!material) return null;
    if (material.getAlphaMode() === "OPAQUE") return null;
    // Many tools call every material see-through: only what is counts.
    const texture = material.getBaseColorTexture();
    const clear =
        material.getBaseColorFactor()[3] < 1 ||
        primitive.getAttribute("COLOR_0")?.getElementSize() === 4 ||
        (texture &&
            images
                .read(texture)
                .data.some((value, i) => i % 4 === 3 && value < 250));
    return clear ? "see-through" : null;
}

/** Triangles in boxes in boxes, so a ray meets few of them. */
class Tree {
    constructor(positions, indices) {
        const count = indices.length / 3;
        this.positions = positions;
        this.indices = indices;
        this.order = Uint32Array.from({ length: count }, (_, i) => i);
        const box = new Float32Array(count * 6);
        for (let t = 0; t < count; t++)
            for (let c = 0; c < 3; c++) {
                const values = [0, 1, 2].map(
                    (i) => positions[indices[t * 3 + i] * 3 + c]
                );
                box[t * 6 + c] = Math.min(...values);
                box[t * 6 + 3 + c] = Math.max(...values);
            }
        this.boxes = [];
        this.links = [];
        this.build(box, 0, count);
        this.boxes = Float32Array.from(this.boxes);
        this.links = Int32Array.from(this.links);
        this.stack = new Int32Array(128);
    }

    /** A node: [first, count] of a leaf, or [-1, its second child]. */
    build(box, from, to) {
        const node = this.links.length / 2;
        const all = [
            Infinity,
            Infinity,
            Infinity,
            -Infinity,
            -Infinity,
            -Infinity,
        ];
        for (let i = from; i < to; i++) {
            const t = this.order[i] * 6;
            for (let c = 0; c < 3; c++) {
                all[c] = Math.min(all[c], box[t + c]);
                all[c + 3] = Math.max(all[c + 3], box[t + c + 3]);
            }
        }
        this.boxes.push(...all);
        this.links.push(from, to - from);
        if (to - from <= 4) return;
        const wide = [0, 1, 2].map((c) => all[c + 3] - all[c]);
        const axis = wide.indexOf(Math.max(...wide));
        const middle = (t) => box[t * 6 + axis] + box[t * 6 + axis + 3];
        this.order.subarray(from, to).sort((a, b) => middle(a) - middle(b));
        const half = (from + to) >> 1;
        this.build(box, from, half);
        this.links[node * 2] = -1;
        this.links[node * 2 + 1] = this.links.length / 2;
        this.build(box, half, to);
    }

    /**
     * The surface a line through a point meets, both ways, no further than
     * `reach` and facing the way the line goes: the nearest one, or with
     * `outer` the one furthest out.
     */
    find(p, d, reach, outer, hit) {
        const { positions, indices, boxes, links, stack, order } = this;
        let best = outer ? -reach : reach;
        hit.triangle = -1;
        let depth = 0;
        stack[depth++] = 0;
        while (depth) {
            const node = stack[--depth];
            let near = outer ? best : -best;
            let far = outer ? reach : best;
            for (let c = 0; c < 3; c++) {
                const low = boxes[node * 6 + c] - p[c];
                const high = boxes[node * 6 + c + 3] - p[c];
                if (Math.abs(d[c]) < 1e-12) {
                    if (low > 1e-9 || high < -1e-9) near = Infinity;
                    continue;
                }
                const a = low / d[c];
                const b = high / d[c];
                near = Math.max(near, Math.min(a, b));
                far = Math.min(far, Math.max(a, b));
            }
            // A flat box of a flat wall is as thin as the numbers allow.
            if (near > far + reach * 1e-5) continue;
            const first = links[node * 2];
            if (first < 0) {
                stack[depth++] = links[node * 2 + 1];
                stack[depth++] = node + 1;
                continue;
            }
            for (let i = first; i < first + links[node * 2 + 1]; i++) {
                const t = order[i];
                const a = indices[t * 3] * 3;
                const b = indices[t * 3 + 1] * 3;
                const c = indices[t * 3 + 2] * 3;
                const ax = positions[a];
                const ay = positions[a + 1];
                const az = positions[a + 2];
                const ex = positions[b] - ax;
                const ey = positions[b + 1] - ay;
                const ez = positions[b + 2] - az;
                const fx = positions[c] - ax;
                const fy = positions[c + 1] - ay;
                const fz = positions[c + 2] - az;
                const hx = d[1] * fz - d[2] * fy;
                const hy = d[2] * fx - d[0] * fz;
                const hz = d[0] * fy - d[1] * fx;
                // Below zero: the triangle faces along the line.
                const facing = ex * hx + ey * hy + ez * hz;
                if (facing > -1e-20) continue;
                const sx = p[0] - ax;
                const sy = p[1] - ay;
                const sz = p[2] - az;
                const u = (sx * hx + sy * hy + sz * hz) / facing;
                if (u < -1e-4 || u > 1.0001) continue;
                const qx = sy * ez - sz * ey;
                const qy = sz * ex - sx * ez;
                const qz = sx * ey - sy * ex;
                const v = (d[0] * qx + d[1] * qy + d[2] * qz) / facing;
                if (v < -1e-4 || u + v > 1.0001) continue;
                const at = (fx * qx + fy * qy + fz * qz) / facing;
                // A layer lies along the surface. What stands up from it, a
                // button's rim, is not one.
                const lies =
                    !outer ||
                    -facing >
                        LAYER *
                            Math.hypot(
                                ey * fz - ez * fy,
                                ez * fx - ex * fz,
                                ex * fy - ey * fx
                            );
                if (
                    lies &&
                    (outer ? at > best && at < reach : Math.abs(at) < best)
                ) {
                    best = outer ? at : Math.abs(at);
                    hit.triangle = t;
                    hit.u = u;
                    hit.v = v;
                }
            }
        }
        return hit.triangle >= 0;
    }
}

/**
 * One mesh's bakeable primitives as one surface. Vertices in one place are
 * one vertex unless bones or expressions move them apart, so nothing but
 * the shape holds a triangle back.
 */
function joined(mesh, primitives) {
    const targets = primitives[0].listTargets().length;
    const starts = [];
    let count = 0;
    let corners = 0;
    for (const one of primitives) {
        starts.push(count);
        const own = one.getAttribute("POSITION").getCount();
        count += own;
        corners += one.getIndices()?.getCount() ?? own;
    }
    const whole = (size, listed) => {
        const out = new Float32Array(count * size);
        let any = false;
        primitives.forEach((one, i) => {
            const accessor = listed(one);
            if (!accessor) return;
            any = true;
            out.set(floats(accessor), starts[i] * size);
        });
        return any ? out : null;
    };
    const positions = whole(3, (one) => one.getAttribute("POSITION"));
    const indices = new Uint32Array(corners);
    const owner = new Uint16Array(corners / 3);
    let at = 0;
    primitives.forEach((one, p) => {
        const own = one.getIndices()?.getArray();
        const length = own?.length ?? one.getAttribute("POSITION").getCount();
        owner.fill(p, at / 3, (at + length) / 3);
        for (let i = 0; i < length; i++)
            indices[at++] = starts[p] + (own ? own[i] : i);
    });
    const joints = whole(4, (one) => one.getAttribute("JOINTS_0"));
    const weights = whole(4, (one) => one.getAttribute("WEIGHTS_0"));
    const moves = Array.from({ length: targets }, (_, i) =>
        whole(3, (one) => one.listTargets()[i]?.getAttribute("POSITION"))
    );
    // Weld.
    const first = new Map();
    const same = new Uint32Array(count);
    for (let i = 0; i < count; i++) {
        const key = [positions, ...moves]
            .filter(Boolean)
            .map((one) => `${one[i * 3]},${one[i * 3 + 1]},${one[i * 3 + 2]}`);
        if (joints && weights)
            for (let j = i * 4; j < i * 4 + 4; j++)
                if (weights[j] > 0.004)
                    key.push(`${joints[j]}:${weights[j].toFixed(2)}`);
        const name = key.join("|");
        const known = first.get(name);
        same[i] = known ?? i;
        if (known === undefined) first.set(name, i);
    }
    const welded = indices.map((index) => same[index]);
    let normals = whole(3, (one) => one.getAttribute("NORMAL"));
    if (!normals || primitives.some((one) => !one.getAttribute("NORMAL")))
        normals = smooth(positions, indices);
    return {
        mesh,
        primitives,
        starts,
        owner,
        positions,
        indices,
        welded,
        normals,
        joints,
        weights,
        moves,
        count,
    };
}

/** What rays look at: everything that stands together, as it came. */
function originalOf(all, images) {
    const count = all.reduce((sum, one) => sum + one.count, 0);
    const corners = all.reduce((sum, one) => sum + one.indices.length, 0);
    const positions = new Float32Array(count * 3);
    const normals = new Float32Array(count * 3);
    const indices = new Uint32Array(corners);
    const owner = new Uint32Array(corners / 3);
    const starts = [];
    const surfaces = [];
    let vertex = 0;
    let corner = 0;
    for (const one of all) {
        positions.set(one.positions, vertex * 3);
        normals.set(one.normals, vertex * 3);
        one.indices.forEach((index, i) => {
            indices[corner + i] = vertex + index;
        });
        one.owner.forEach((p, t) => {
            owner[corner / 3 + t] = surfaces.length + p;
        });
        one.primitives.forEach((primitive, p) => {
            starts.push(vertex + one.starts[p]);
            surfaces.push(
                surfaceOf(primitive.getMaterial(), primitive, images)
            );
        });
        vertex += one.count;
        corner += one.indices.length;
    }
    return {
        positions,
        normals,
        indices,
        owner,
        starts,
        surfaces,
        tree: new Tree(positions, indices),
    };
}

/** Normals of a mesh, each corner counted by its angle. */
function smooth(positions, indices) {
    const normals = new Float32Array(positions.length);
    const at = (index) => [
        positions[index * 3],
        positions[index * 3 + 1],
        positions[index * 3 + 2],
    ];
    for (let i = 0; i < indices.length; i += 3) {
        const points = [at(indices[i]), at(indices[i + 1]), at(indices[i + 2])];
        const side = (a, b) => [0, 1, 2].map((c) => b[c] - a[c]);
        const e = side(points[0], points[1]);
        const f = side(points[0], points[2]);
        const n = [
            e[1] * f[2] - e[2] * f[1],
            e[2] * f[0] - e[0] * f[2],
            e[0] * f[1] - e[1] * f[0],
        ];
        const length = Math.hypot(...n);
        if (!length) continue;
        for (let c = 0; c < 3; c++) {
            const p = side(points[c], points[(c + 1) % 3]);
            const q = side(points[c], points[(c + 2) % 3]);
            const cos =
                (p[0] * q[0] + p[1] * q[1] + p[2] * q[2]) /
                (Math.hypot(...p) * Math.hypot(...q) || 1);
            const angle = Math.acos(Math.max(-1, Math.min(1, cos)));
            for (let k = 0; k < 3; k++)
                normals[indices[i + c] * 3 + k] += (n[k] / length) * angle;
        }
    }
    for (let i = 0; i < normals.length; i += 3) {
        const length = Math.hypot(normals[i], normals[i + 1], normals[i + 2]);
        // Only on triangles without a surface: any direction is right.
        if (!length) normals[i + 1] = 1;
        else for (let c = 0; c < 3; c++) normals[i + c] /= length;
    }
    return normals;
}

/** A joined mesh, ready to be simplified to any error. */
function part(one, { copies, scale }, held, simplifier) {
    const extent = simplifier.getScale(one.positions, 3) || 1;
    const columns = [];
    const weights = [];
    if (one.joints && one.weights)
        for (let c = 0; c < 4; c++) {
            const mix = new Float32Array(one.count);
            for (let i = 0; i < one.count * 4; i++) {
                // Fixed signs per bone: other bones, other sums.
                const sign =
                    Math.imul(one.joints[i] + 1, 0x9e3779b1 + c * 0x5bd1e995) &
                    0x10000
                        ? 1
                        : -1;
                mix[i >> 2] += sign * one.weights[i];
            }
            columns.push(mix);
            weights.push(SKIN_WEIGHT);
        }
    // Many expressions are mixed into six columns the same way.
    const mixed = Array.from(
        { length: one.moves.length ? 6 : 0 },
        () => new Float32Array(one.count)
    );
    one.moves.forEach((move, m) => {
        for (let i = 0; move && i < one.count * 3; i++)
            for (let c = 0; c < 6; c++) {
                const sign =
                    Math.imul(
                        m * 3 + (i % 3) + 1,
                        0x85ebca6b + c * 0xc2b2ae35
                    ) & 0x10000
                        ? 1
                        : -1;
                mixed[c][Math.floor(i / 3)] += (sign * move[i]) / extent;
            }
    });
    for (const column of mixed) {
        columns.push(column);
        weights.push(MORPH_WEIGHT);
    }
    // meshoptimizer wants one column at least.
    if (!columns.length) {
        columns.push(new Float32Array(one.count));
        weights.push(0);
    }
    const values = new Float32Array(one.count * columns.length);
    columns.forEach((column, c) => {
        for (let i = 0; i < one.count; i++)
            values[i * columns.length + c] = column[i];
    });
    const metres = extent * scale;
    return {
        ...one,
        copies,
        scale,
        metres,
        at(error) {
            const [indices, made] = simplifier.simplifyWithAttributes(
                one.welded,
                one.positions,
                3,
                values,
                columns.length,
                weights,
                held(one),
                0,
                Math.min(1, error / metres),
                ["Permissive"]
            );
            return { indices, error: made * metres };
        },
    };
}

/** A grower of flat arrays, one row per new vertex. */
const rows = (source, size, order) => {
    const out = new source.constructor(order.length * size);
    order.forEach((from, to) => {
        for (let c = 0; c < size; c++)
            out[to * size + c] = source[from * size + c];
    });
    return out;
};

/** The light mesh: a vertex for every place it has in the picture. */
function lightMesh(one, indices, charts, side) {
    const normals = smooth(one.positions, indices);
    const chartOf = new Int32Array(indices.length / 3);
    charts.forEach((chart, c) => {
        for (const t of chart.triangles) chartOf[t] = c;
    });
    const order = [];
    const uv = [];
    const tangents = [];
    const now = new Map();
    const corners = new Uint32Array(indices.length);
    for (let i = 0; i < indices.length; i++) {
        const index = indices[i];
        const c = chartOf[Math.floor(i / 3)];
        const key = `${index},${c}`;
        if (!now.has(key)) {
            now.set(key, order.length);
            order.push(index);
            const chart = charts[c];
            const p = one.positions.subarray(index * 3, index * 3 + 3);
            const n = normals.subarray(index * 3, index * 3 + 3);
            const along = (axis) =>
                p[0] * axis[0] + p[1] * axis[1] + p[2] * axis[2];
            uv.push(
                (chart.at[0] +
                    (along(chart.u) - chart.from[0]) * chart.pixels) /
                    side,
                (chart.at[1] +
                    (along(chart.v) - chart.from[1]) * chart.pixels) /
                    side
            );
            // The chart's own direction, laid on the surface. Pictures go
            // down and v goes with them, so the third one turns over.
            const lean =
                n[0] * chart.u[0] + n[1] * chart.u[1] + n[2] * chart.u[2];
            let t = [0, 1, 2].map((k) => chart.u[k] - n[k] * lean);
            // It stands straight up on it: any direction across will do.
            if (Math.hypot(...t) < 1e-3)
                t = [
                    n[1] * chart.v[2] - n[2] * chart.v[1],
                    n[2] * chart.v[0] - n[0] * chart.v[2],
                    n[0] * chart.v[1] - n[1] * chart.v[0],
                ];
            const length = Math.hypot(...t) || 1;
            tangents.push(t[0] / length, t[1] / length, t[2] / length, -1);
        }
        corners[i] = now.get(key);
    }
    return {
        order,
        indices: corners,
        positions: rows(one.positions, 3, order),
        normals: rows(normals, 3, order),
        uv: Float32Array.from(uv),
        tangents: Float32Array.from(tangents),
    };
}

/** Float pictures, filled a sample at a time. */
function canvas(side) {
    const make = (size) => new Float32Array(side * side * size);
    return {
        side,
        // The triangle a pixel belongs to, of the mesh that has it.
        owner: new Int32Array(side * side).fill(-1),
        seen: make(1),
        colour: make(3),
        normal: make(3),
        rough: make(3),
        glow: make(3),
    };
}

/** What the original looks like where a ray met it, added to a pixel. */
function shade(one, hit, pixel, picture, basis) {
    const { triangle, u, v } = hit;
    const surface = one.surfaces[one.owner[triangle]];
    const start = one.starts[one.owner[triangle]];
    const w = 1 - u - v;
    const corners = one.indices.subarray(triangle * 3, triangle * 3 + 3);
    const mix = (values, size, c, from = 0) =>
        w * values[(corners[0] - from) * size + c] +
        u * values[(corners[1] - from) * size + c] +
        v * values[(corners[2] - from) * size + c];
    const texel = [1, 1, 1, 1];
    const look = (slot) =>
        slot.sample(
            mix(slot.uv, 2, 0, start),
            mix(slot.uv, 2, 1, start),
            texel
        );
    if (surface.base) look(surface.base);
    for (let c = 0; c < 3; c++)
        picture.colour[pixel * 3 + c] +=
            surface.factor[c] *
            texel[c] *
            (surface.colours
                ? mix(surface.colours.values, surface.colours.size, c, start)
                : 1);
    texel.fill(1);
    if (surface.shade) look(surface.shade);
    const dark = 1 + surface.shadeStrength * (texel[0] - 1);
    texel.fill(1);
    if (surface.metalRough) look(surface.metalRough);
    picture.rough[pixel * 3] += dark;
    picture.rough[pixel * 3 + 1] += surface.rough * texel[1];
    picture.rough[pixel * 3 + 2] += surface.metal * texel[2];
    texel.fill(1);
    if (surface.glowing) look(surface.glowing);
    for (let c = 0; c < 3; c++)
        picture.glow[pixel * 3 + c] += surface.glow[c] * texel[c];

    let n = [0, 1, 2].map((c) => mix(one.normals, 3, c));
    if (surface.bumps) n = bumped(one, surface, corners, start, n, look, texel);
    // Said in the light mesh's own directions, as a shader will undo it.
    const { t, b, m } = basis;
    const cross = (p, q) => [
        p[1] * q[2] - p[2] * q[1],
        p[2] * q[0] - p[0] * q[2],
        p[0] * q[1] - p[1] * q[0],
    ];
    const dot = (p, q) => p[0] * q[0] + p[1] * q[1] + p[2] * q[2];
    const all = dot(t, cross(b, m)) || 1;
    const out = [
        dot(n, cross(b, m)) / all,
        dot(n, cross(m, t)) / all,
        dot(n, cross(t, b)) / all,
    ];
    const length = Math.hypot(...out) || 1;
    for (let c = 0; c < 3; c++)
        picture.normal[pixel * 3 + c] += out[c] / length;
    picture.seen[pixel]++;
}

/** The original's own normal map at a point. */
function bumped(one, surface, corners, start, n, look, texel) {
    look(surface.bumps);
    const { uv } = surface.bumps;
    const [a, b, c] = corners;
    const side = (values, size, k, p, q, from) =>
        values[(q - from) * size + k] - values[(p - from) * size + k];
    const [u1, v1] = [0, 1].map((k) => side(uv, 2, k, a, b, start));
    const [u2, v2] = [0, 1].map((k) => side(uv, 2, k, a, c, start));
    const area = u1 * v2 - u2 * v1;
    if (!area) return n;
    const e = [0, 1, 2].map((k) => side(one.positions, 3, k, a, b, 0));
    const f = [0, 1, 2].map((k) => side(one.positions, 3, k, a, c, 0));
    const lean = (raw) => {
        const over = raw[0] * n[0] + raw[1] * n[1] + raw[2] * n[2];
        const flat = raw.map((value, k) => value - n[k] * over);
        const length = Math.hypot(...flat) || 1;
        return flat.map((value) => value / length);
    };
    const t = lean(e.map((value, k) => (value * v2 - f[k] * v1) / area));
    // Green points up in glTF, and v goes down.
    const s = lean(e.map((value, k) => (value * u2 - f[k] * u1) / area));
    const x = (texel[0] * 2 - 1) * surface.bump;
    const y = (texel[1] * 2 - 1) * surface.bump;
    const z = texel[2] * 2 - 1;
    return n.map((value, k) => t[k] * x + s[k] * y + value * z);
}

/** Bake one light mesh's triangles into the pictures. */
function paint(original, light, { made, reach }, picture) {
    const { tree } = original;
    const { side, owner } = picture;
    const pixels = [];
    const hit = { triangle: -1, u: 0, v: 0 };
    const corner = (t, c) => light.indices[t * 3 + c];
    const flat = (t) =>
        [0, 1, 2].map((c) => [
            light.uv[corner(t, c) * 2] * side,
            light.uv[corner(t, c) * 2 + 1] * side,
        ]);
    const shares = ([a, b, c], x, y, out) => {
        const area =
            (b[0] - a[0]) * (c[1] - a[1]) - (c[0] - a[0]) * (b[1] - a[1]);
        out[1] =
            ((x - a[0]) * (c[1] - a[1]) - (c[0] - a[0]) * (y - a[1])) / area;
        out[2] =
            ((b[0] - a[0]) * (y - a[1]) - (x - a[0]) * (b[1] - a[1])) / area;
        out[0] = 1 - out[1] - out[2];
        return area;
    };
    const share = [0, 0, 0];
    const count = light.indices.length / 3;
    // Whose pixel it is: first who covers its middle, then who is beside
    // it, so the edge of a chart is baked too and not guessed.
    for (const beyond of [0, 1])
        for (let t = 0; t < count; t++) {
            const points = flat(t);
            const box = (k, pick, by) =>
                pick(...points.map((point) => point[k])) + by;
            const x0 = Math.max(0, Math.floor(box(0, Math.min, -beyond)));
            const x1 = Math.min(side - 1, Math.ceil(box(0, Math.max, beyond)));
            const y0 = Math.max(0, Math.floor(box(1, Math.min, -beyond)));
            const y1 = Math.min(side - 1, Math.ceil(box(1, Math.max, beyond)));
            for (let y = y0; y <= y1; y++)
                for (let x = x0; x <= x1; x++) {
                    if (owner[y * side + x] >= 0) continue;
                    const area = shares(points, x + 0.5, y + 0.5, share);
                    if (!area) continue;
                    let inside = Math.min(...share) >= 0;
                    if (!inside && beyond)
                        inside = share.every((value, c) => {
                            const p = points[(c + 1) % 3];
                            const q = points[(c + 2) % 3];
                            const edge = Math.hypot(p[0] - q[0], p[1] - q[1]);
                            return (value * Math.abs(area)) / edge > -1;
                        });
                    if (inside) {
                        owner[y * side + x] = t;
                        pixels.push(y * side + x);
                    }
                }
        }
    const point = [0, 0, 0];
    const basis = { t: [0, 0, 0], b: [0, 0, 0], m: [0, 0, 0] };
    const third = new Float32Array(light.normals.length);
    for (let i = 0; i < third.length; i += 3) {
        const n = light.normals.subarray(i, i + 3);
        const at = (i / 3) * 4;
        const t = light.tangents.subarray(at, at + 4);
        third[i] = (n[1] * t[2] - n[2] * t[1]) * t[3];
        third[i + 1] = (n[2] * t[0] - n[0] * t[2]) * t[3];
        third[i + 2] = (n[0] * t[1] - n[1] * t[0]) * t[3];
    }
    const gather = (values, size, t, out) => {
        for (let c = 0; c < 3; c++)
            out[c] =
                share[0] * values[corner(t, 0) * size + c] +
                share[1] * values[corner(t, 1) * size + c] +
                share[2] * values[corner(t, 2) * size + c];
    };
    const level = (out) => {
        const length = Math.hypot(out[0], out[1], out[2]) || 1;
        for (let c = 0; c < 3; c++) out[c] /= length;
    };
    let last = -1;
    let points = null;
    for (const pixel of pixels) {
        const t = owner[pixel];
        if (t !== last) points = flat(t);
        last = t;
        for (let ray = 0; ray < RAYS * RAYS; ray++) {
            shares(
                points,
                (pixel % side) + ((ray % RAYS) + 0.5) / RAYS,
                Math.floor(pixel / side) +
                    (Math.floor(ray / RAYS) + 0.5) / RAYS,
                share
            );
            gather(light.positions, 3, t, point);
            gather(light.normals, 3, t, basis.m);
            gather(light.tangents, 4, t, basis.t);
            gather(third, 3, t, basis.b);
            for (const one_ of [basis.m, basis.t, basis.b]) level(one_);
            // Clothes on skin, closer than the shape may move: one may now
            // come through the other, so both are painted as the outer.
            if (
                tree.find(point, basis.m, made, true, hit) ||
                tree.find(point, basis.m, reach, false, hit) ||
                tree.find(point, basis.m, reach * 6, false, hit)
            )
                shade(original, hit, pixel, picture, basis);
        }
    }
}

/**
 * Grow every chart into the gap round it, a pixel at a time, so a pixel
 * drawn half off its edge doesn't mix in the chart next door.
 */
function grow(pictures, seen, side, by) {
    let edge = [];
    for (let i = 0; i < seen.length; i++) if (seen[i]) edge.push(i);
    const known = Uint8Array.from(seen, (count) => (count ? 1 : 0));
    const beside = (i, visit) => {
        const x = i % side;
        const y = (i - x) / side;
        for (let dy = -1; dy <= 1; dy++)
            for (let dx = -1; dx <= 1; dx++)
                if (
                    x + dx >= 0 &&
                    x + dx < side &&
                    y + dy >= 0 &&
                    y + dy < side
                )
                    visit(i + dy * side + dx);
    };
    for (let step = 0; step < by; step++) {
        const next = new Set();
        for (const i of edge)
            beside(i, (other) => {
                if (!known[other]) next.add(other);
            });
        for (const i of next) {
            let count = 0;
            beside(i, (other) => {
                if (known[other] !== 1) return;
                count++;
                for (const values of pictures)
                    for (let c = 0; c < 3; c++)
                        values[i * 3 + c] += values[other * 3 + c];
            });
            for (const values of pictures)
                for (let c = 0; c < 3; c++) values[i * 3 + c] /= count;
            // Not to be averaged from before the whole step is done.
            known[i] = 2;
        }
        for (const i of next) known[i] = 1;
        edge = [...next];
    }
    return known;
}

/**
 * Every empty pixel gets what is nearest, coarser with distance, so the
 * smaller versions a phone draws from never mix in what isn't there.
 */
function fill(values, seen, side) {
    if (side === 1) return;
    const half = side >> 1;
    const small = new Float32Array(half * half * 3);
    const known = new Float32Array(half * half);
    for (let y = 0; y < side; y++)
        for (let x = 0; x < side; x++) {
            const from = y * side + x;
            if (!seen[from]) continue;
            const to = (y >> 1) * half + (x >> 1);
            known[to]++;
            for (let c = 0; c < 3; c++)
                small[to * 3 + c] += values[from * 3 + c];
        }
    for (let i = 0; i < known.length; i++)
        if (known[i]) for (let c = 0; c < 3; c++) small[i * 3 + c] /= known[i];
    fill(small, known, half);
    for (let y = 0; y < side; y++)
        for (let x = 0; x < side; x++) {
            const to = y * side + x;
            if (seen[to]) continue;
            const from = (y >> 1) * half + (x >> 1);
            for (let c = 0; c < 3; c++)
                values[to * 3 + c] = small[from * 3 + c];
        }
}

/** A float picture as a .png, or null when it is one value all over. */
function png(PNG, values, seen, side, encode) {
    const image = new PNG({ width: side, height: side, colorType: 2 });
    let plain = true;
    let first = -1;
    for (let i = 0; i < side * side; i++) {
        const out = encode(
            values[i * 3],
            values[i * 3 + 1],
            values[i * 3 + 2]
        ).map(byte);
        image.data.set(out, i * 4);
        image.data[i * 4 + 3] = 255;
        if (!seen[i]) continue;
        if (first < 0) first = i;
        for (let c = 0; c < 3; c++)
            if (Math.abs(out[c] - image.data[first * 4 + c]) > 1) plain = false;
    }
    if (plain) return null;
    return PNG.sync.write(image, { colorType: 2, deflateLevel: 9 });
}

/**
 * A lighter model with its detail in pictures.
 *
 * @param {import("@gltf-transform/core").Document} document
 * @param {{ side: number, triangles?: number, error?: number }} wanted
 */
export async function bakeModel(
    document,
    { side, triangles, error },
    core,
    meshopt
) {
    const root = document.getRoot();
    for (const { extensionName } of root.listExtensionsUsed())
        if (!KNOWN.has(extensionName))
            throw new FitProblem(
                `it uses ${extensionName}, which a baked picture can't hold. Leave --bake out`
            );
    const images = await reader();
    const groups = groupsOf(root, core);
    const reasons = new Set();
    const parts = [];
    let rest = 0;
    let before = 0;
    const cornersOf = (one) =>
        one.getIndices()?.getCount() ?? one.getAttribute("POSITION").getCount();
    for (const group of groups) {
        const byMesh = new Map();
        for (const one of group.primitives) {
            const drawn = (cornersOf(one) / 3) * group.copies;
            before += drawn;
            const why = unbakeable(one, core, images);
            if (why) {
                reasons.add(why);
                rest += drawn;
                continue;
            }
            const mesh = one
                .listParents()
                .find((parent) => parent instanceof core.Mesh);
            byMesh.set(mesh, [...(byMesh.get(mesh) ?? []), one]);
        }
        const all = [...byMesh].map(([mesh, list]) => joined(mesh, list));
        // Where two meshes meet, neither moves: nothing would tell the
        // other.
        const places = new Map();
        all.forEach((one, m) => {
            for (const index of one.welded) {
                const key = one.positions
                    .subarray(index * 3, index * 3 + 3)
                    .join();
                const known = places.get(key);
                places.set(key, known === undefined || known === m ? m : -1);
            }
        });
        const held = (one) => {
            const lock = new Uint8Array(one.count);
            for (const index of one.welded)
                if (
                    places.get(
                        one.positions.subarray(index * 3, index * 3 + 3).join()
                    ) === -1
                )
                    lock[index] = 1;
            return lock;
        };
        const together = { all };
        for (const one of all)
            parts.push(
                part(
                    Object.assign(one, { together }),
                    group,
                    (own) => (own.lock ??= held(own)),
                    meshopt.MeshoptSimplifier
                )
            );
    }
    if (!parts.length)
        throw new FitProblem(
            `nothing in it can be baked (${[...reasons].join(", ")})`
        );
    const budget = (triangles ?? Infinity) - rest;
    if (budget <= 0)
        throw new FitProblem(
            `${rest} triangles in it are ${[...reasons].join(
                ", "
            )} and can't be baked: ask for more, or leave --bake out`
        );
    let fitted = simplify(parts, error ?? 0);
    if (fitted.triangles > budget) fitted = toBudget(parts, budget);
    const drawn = parts
        .map((one, i) => ({ one, ...fitted.results[i] }))
        .filter(({ indices }) => indices.length);
    const unwrapped = unwrap(
        drawn.map(({ one, indices }) => ({
            positions: one.positions,
            indices,
            scale: one.scale,
        })),
        side
    );
    if (!unwrapped)
        throw new FitProblem(
            `it is too many small pieces for a picture of ${side}: give --bake a larger one`
        );
    const picture = canvas(side);
    const lights = drawn.map(({ one, indices, error: made }, mesh) => {
        const light = lightMesh(
            one,
            indices,
            unwrapped.charts.filter((chart) => chart.mesh === mesh),
            side
        );
        const { together } = one;
        together.original ??= originalOf(together.all, images);
        // The layer beside this one may have moved more than it did.
        const most = Math.max(
            ...drawn
                .filter((other) => other.one.together === together)
                .map((other) => other.error)
        );
        const pixel = 1 / unwrapped.perMetre;
        paint(
            together.original,
            light,
            {
                made: Math.max(most, pixel / 10) / one.scale,
                reach: Math.max(made * 3, pixel * 2) / one.scale,
            },
            picture
        );
        return light;
    });

    const { seen } = picture;
    const pictures = ["colour", "rough", "glow", "normal"].map(
        (name) => picture[name]
    );
    for (const values of pictures)
        for (let i = 0; i < seen.length; i++)
            if (seen[i])
                for (let c = 0; c < 3; c++) values[i * 3 + c] /= seen[i];
    const grown = grow(pictures, seen, side, Math.max(2, side / 256));
    for (const values of pictures) fill(values, grown, side);
    const buffer = root.listBuffers()[0];
    const { PNG } = images;
    const average = (values) => {
        const sum = [0, 0, 0];
        let count = 0;
        for (let i = 0; i < seen.length; i++)
            if (seen[i]) {
                count++;
                for (let c = 0; c < 3; c++) sum[c] += values[i * 3 + c];
            }
        return sum.map((value) => value / (count || 1));
    };
    const texture = (name, encode) => {
        const bytes = png(PNG, picture[name], seen, side, encode);
        return (
            bytes &&
            document
                .createTexture(`baked-${name}`)
                .setImage(bytes)
                .setMimeType("image/png")
        );
    };
    const asIs = (...values) => values;
    const materials = drawn.flatMap(({ one }) =>
        one.primitives.map((primitive) => primitive.getMaterial())
    );
    const baked = document
        .createMaterial("baked")
        .setDoubleSided(materials.some((one) => one?.getDoubleSided()));
    const colour = texture("colour", (...values) => values.map(toSrgb));
    baked.setBaseColorTexture(colour);
    if (!colour) baked.setBaseColorFactor([...average(picture.colour), 1]);
    const unlit = materials.every((one) =>
        one?.getExtension("KHR_materials_unlit")
    );
    if (unlit)
        baked.setExtension(
            "KHR_materials_unlit",
            materials[0].getExtension("KHR_materials_unlit")
        );
    else {
        baked.setNormalTexture(
            texture("normal", (x, y, z) => {
                const length = Math.hypot(x, y, z) || 1;
                return [x, y, z].map((one) => (one / length) * 0.5 + 0.5);
            })
        );
        const rough = texture("rough", asIs);
        const [, r, m] = average(picture.rough);
        baked
            .setMetallicRoughnessTexture(rough)
            .setOcclusionTexture(
                materials.some((one) => one?.getOcclusionTexture())
                    ? rough
                    : null
            )
            .setRoughnessFactor(rough ? 1 : r)
            .setMetallicFactor(rough ? 1 : m);
        const glow = texture("glow", (...values) => values.map(toSrgb));
        baked
            .setEmissiveTexture(glow)
            .setEmissiveFactor(glow ? [1, 1, 1] : average(picture.glow));
    }

    const accessor = (type, array) =>
        document
            .createAccessor()
            .setType(type)
            .setArray(array)
            .setBuffer(buffer);
    drawn.forEach(({ one }, i) => {
        const light = lights[i];
        const [first, ...others] = one.primitives;
        for (const other of others) one.mesh.removePrimitive(other);
        for (const semantic of first.listSemantics())
            first.setAttribute(semantic, null);
        const Index = light.order.length < 65535 ? Uint16Array : Uint32Array;
        first
            .setMaterial(baked)
            .setIndices(accessor("SCALAR", Index.from(light.indices)))
            .setAttribute("POSITION", accessor("VEC3", light.positions))
            .setAttribute("NORMAL", accessor("VEC3", light.normals))
            .setAttribute("TEXCOORD_0", accessor("VEC2", light.uv));
        if (baked.getNormalTexture())
            first.setAttribute("TANGENT", accessor("VEC4", light.tangents));
        if (one.joints && one.weights)
            first
                .setAttribute(
                    "JOINTS_0",
                    accessor(
                        "VEC4",
                        Uint16Array.from(rows(one.joints, 4, light.order))
                    )
                )
                .setAttribute(
                    "WEIGHTS_0",
                    accessor("VEC4", rows(one.weights, 4, light.order))
                );
        first.listTargets().forEach((target, t) => {
            for (const semantic of target.listSemantics())
                target.setAttribute(semantic, null);
            const move = one.moves[t] ?? new Float32Array(one.positions.length);
            target.setAttribute(
                "POSITION",
                accessor("VEC3", rows(move, 3, light.order))
            );
        });
    });
    return {
        before,
        after: fitted.triangles + rest,
        error: Math.max(...fitted.results.map((one) => one.error)),
        kept: rest,
    };
}
