// A new set of texture coordinates for a mesh: every triangle gets a place
// of its own in one square picture, so something can be baked into it
// (bakeModel.mjs). Triangles that face about the same way and touch become
// one chart, laid flat along their average direction, and the charts are
// packed on shelves at one scale, so a metre has the same number of pixels
// everywhere.

/** How far a triangle may turn from its chart's direction (cosine). */
const TURN = 0.6;
/** A crumb of a chart may join a neighbour that is turned further. */
const CRUMB_TURN = 0.25;
const CRUMB = 4;

const sub = (a, b) => [a[0] - b[0], a[1] - b[1], a[2] - b[2]];
const dot = (a, b) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
const cross = (a, b) => [
    a[1] * b[2] - a[2] * b[1],
    a[2] * b[0] - a[0] * b[2],
    a[0] * b[1] - a[1] * b[0],
];
const unit = (a) => {
    const length = Math.hypot(...a) || 1;
    return [a[0] / length, a[1] / length, a[2] / length];
};

/** Two directions across `axis`, at a right angle to each other. */
function across(axis) {
    const least = axis.map(Math.abs);
    const other = [0, 0, 0];
    other[least.indexOf(Math.min(...least))] = 1;
    const u = unit(cross(other, axis));
    return [u, cross(axis, u)];
}

/** Which charts the triangles belong to. */
function chartsOf(indices, normals, areas) {
    const count = indices.length / 3;
    const beside = Array.from({ length: count }, () => []);
    const edges = new Map();
    for (let t = 0; t < count; t++)
        for (let c = 0; c < 3; c++) {
            const a = indices[t * 3 + c];
            const b = indices[t * 3 + ((c + 1) % 3)];
            const key = a < b ? `${a},${b}` : `${b},${a}`;
            const other = edges.get(key);
            if (other === undefined) edges.set(key, t);
            else {
                beside[t].push(other);
                beside[other].push(t);
            }
        }
    const chart = new Int32Array(count).fill(-1);
    const charts = [];
    const order = [...areas.keys()].sort((a, b) => areas[b] - areas[a]);
    for (const seed of order) {
        if (chart[seed] >= 0) continue;
        const one = { triangles: [], sum: [0, 0, 0] };
        const waiting = [seed];
        while (waiting.length) {
            const t = waiting.pop();
            if (chart[t] >= 0) continue;
            const facing = one.triangles.length ? unit(one.sum) : normals[t];
            // The seed itself always, also when it is too thin to face anywhere.
            if (one.triangles.length && dot(facing, normals[t]) < TURN)
                continue;
            chart[t] = charts.length;
            one.triangles.push(t);
            for (let c = 0; c < 3; c++) one.sum[c] += normals[t][c] * areas[t];
            // Nearest in direction last, so it is looked at first.
            waiting.push(
                ...beside[t]
                    .filter((next) => chart[next] < 0)
                    .sort(
                        (a, b) =>
                            dot(normals[a], facing) - dot(normals[b], facing)
                    )
            );
        }
        charts.push(one);
    }
    // The average moved on while a chart grew: what it left behind, and
    // the crumbs, go where they fit best.
    const settle = (t, limit) => {
        let best = -1;
        let most = limit;
        for (const next of beside[t]) {
            if (chart[next] === chart[t]) continue;
            const turn = dot(unit(charts[chart[next]].sum), normals[t]);
            if (turn > most) {
                most = turn;
                best = chart[next];
            }
        }
        if (best < 0) return false;
        charts[chart[t]].triangles = charts[chart[t]].triangles.filter(
            (one) => one !== t
        );
        chart[t] = best;
        charts[best].triangles.push(t);
        return true;
    };
    for (const one of charts)
        if (one.triangles.length <= CRUMB)
            for (const t of [...one.triangles]) settle(t, CRUMB_TURN);
    for (let t = 0; t < count; t++)
        if (dot(unit(charts[chart[t]].sum), normals[t]) < CRUMB_TURN / 2)
            if (!settle(t, CRUMB_TURN)) {
                charts[chart[t]].triangles = charts[chart[t]].triangles.filter(
                    (one) => one !== t
                );
                chart[t] = charts.length;
                charts.push({ triangles: [t], sum: normals[t] });
            }
    return charts.filter((one) => one.triangles.length);
}

/** Does the triangle's inside lie on cells another one has? */
function cellsOf(points, cell, visit) {
    const [a, b, c] = points;
    const area = (b[0] - a[0]) * (c[1] - a[1]) - (c[0] - a[0]) * (b[1] - a[1]);
    if (Math.abs(area) < 1e-20) return;
    const low = [0, 1].map((i) =>
        Math.floor(Math.min(a[i], b[i], c[i]) / cell)
    );
    const high = [0, 1].map((i) =>
        Math.floor(Math.max(a[i], b[i], c[i]) / cell)
    );
    for (let y = low[1]; y <= high[1]; y++)
        for (let x = low[0]; x <= high[0]; x++) {
            const at = [(x + 0.5) * cell, (y + 0.5) * cell];
            const side = (p, q) =>
                ((q[0] - p[0]) * (at[1] - p[1]) -
                    (at[0] - p[0]) * (q[1] - p[1])) /
                area;
            // Well inside: neighbours share the cells on their edge.
            if (side(a, b) > 0.02 && side(b, c) > 0.02 && side(c, a) > 0.02)
                if (visit(`${x},${y}`) === false) return;
        }
}

/** Lay a chart flat; what would lie on top of it is handed back. */
function flatten(one, indices, positions, cell) {
    // Triangles as thin as a line face nowhere: any side will do.
    const axis = Math.hypot(...one.sum) ? unit(one.sum) : [0, 1, 0];
    const [u, v] = across(axis);
    const flat = new Map();
    const left = [];
    const taken = new Set();
    const kept = [];
    for (const t of one.triangles) {
        const points = [0, 1, 2].map((c) => {
            const index = indices[t * 3 + c];
            if (!flat.has(index)) {
                const p = positions.subarray(index * 3, index * 3 + 3);
                flat.set(index, [dot(p, u), dot(p, v)]);
            }
            return flat.get(index);
        });
        const mine = [];
        let free = true;
        cellsOf(points, cell, (key) => {
            free = !taken.has(key);
            mine.push(key);
            return free;
        });
        if (!free) {
            left.push(t);
            continue;
        }
        for (const key of mine) taken.add(key);
        kept.push(t);
    }
    return { u, v, flat, triangles: kept, left };
}

/** Turn a chart so that the box round it is as small as it gets. */
function turned(chart, indices) {
    const used = new Set(
        chart.triangles.flatMap((t) => [...indices.subarray(t * 3, t * 3 + 3)])
    );
    let best = null;
    for (let step = 0; step < 18; step++) {
        const angle = (step / 18) * (Math.PI / 2);
        const [cos, sin] = [Math.cos(angle), Math.sin(angle)];
        const min = [Infinity, Infinity];
        const max = [-Infinity, -Infinity];
        for (const index of used) {
            const [x, y] = chart.flat.get(index);
            const at = [x * cos - y * sin, x * sin + y * cos];
            for (let i = 0; i < 2; i++) {
                min[i] = Math.min(min[i], at[i]);
                max[i] = Math.max(max[i], at[i]);
            }
        }
        const area = (max[0] - min[0]) * (max[1] - min[1]);
        if (!best || area < best.area) best = { area, cos, sin, min, max };
    }
    const { cos, sin, min, max } = best;
    let u = [0, 1, 2].map((i) => chart.u[i] * cos - chart.v[i] * sin);
    let v = [0, 1, 2].map((i) => chart.u[i] * sin + chart.v[i] * cos);
    let size = [max[0] - min[0], max[1] - min[1]];
    let from = min;
    if (size[1] > size[0]) {
        // Lying down: shelves pack low things better. A quarter turn.
        [u, v] = [v, u.map((one) => -one)];
        from = [min[1], -max[0]];
        size = [size[1], size[0]];
    }
    return { triangles: chart.triangles, u, v, from, size };
}

/** Shelves, highest first. The height used, or Infinity. */
function shelve(charts, scale, side, gap) {
    let [x, y, shelf] = [gap, gap, 0];
    for (const one of charts) {
        const wide = Math.ceil(one.size[0] * scale) + gap;
        const high = Math.ceil(one.size[1] * scale) + gap;
        if (wide + gap > side) return Infinity;
        if (x + wide > side) {
            [x, y, shelf] = [gap, y + shelf, 0];
        }
        one.at = [x, y];
        x += wide;
        shelf = Math.max(shelf, high);
    }
    return y + shelf;
}

/**
 * Unwrap meshes into one square of `side` pixels.
 *
 * @param {{ positions: Float32Array, indices: Uint32Array,
 *   scale: number }[]} meshes `scale`: metres per unit
 * @returns {{ charts: { mesh: number, triangles: number[], u: number[],
 *   v: number[], at: number[], from: number[], pixels: number }[],
 *   perMetre: number }} a point of a chart is at pixel
 *   `at + (point . [u, v] - from) * pixels`
 */
export function unwrap(meshes, side) {
    const gap = Math.max(2, Math.round(side / 256));
    const all = [];
    let surface = 0;
    const measured = meshes.map(({ positions, indices, scale }) => {
        const count = indices.length / 3;
        const normals = [];
        const areas = new Float64Array(count);
        for (let t = 0; t < count; t++) {
            const [a, b, c] = [0, 1, 2].map((i) => {
                const at = indices[t * 3 + i] * 3;
                return positions.subarray(at, at + 3);
            });
            const normal = cross(sub(b, a), sub(c, a));
            areas[t] = Math.hypot(...normal) / 2;
            normals.push(unit(normal));
            surface += areas[t] * scale * scale;
        }
        return { normals, areas };
    });
    const pixel = Math.sqrt(surface) / side || 1;
    meshes.forEach(({ positions, indices, scale }, mesh) => {
        const { normals, areas } = measured[mesh];
        const waiting = chartsOf(indices, normals, areas);
        while (waiting.length) {
            const one = waiting.pop();
            const chart = flatten(one, indices, positions, pixel / scale);
            if (chart.left.length)
                waiting.push({ triangles: chart.left, sum: one.sum });
            all.push({ mesh, scale, ...turned(chart, indices) });
        }
    });
    for (const one of all) one.size = one.size.map((at) => at * one.scale);
    all.sort((a, b) => b.size[1] - a.size[1]);
    let low = 0;
    let high = (side / Math.sqrt(surface || 1)) * 1.5;
    for (let step = 0; step < 24; step++) {
        const middle = (low + high) / 2;
        if (shelve(all, middle, side, gap) + gap <= side) low = middle;
        else high = middle;
    }
    // Too many charts for their gaps alone: nothing fits at any scale.
    if (!low) return null;
    shelve(all, low, side, gap);
    return {
        perMetre: low,
        charts: all.map(({ mesh, scale, triangles, u, v, at, from }) => ({
            mesh,
            triangles,
            u,
            v,
            at,
            from,
            pixels: low * scale,
        })),
    };
}
