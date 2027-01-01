const add = (a, b, k = 1) => [
	a[0] + b[0] * k,
	a[1] + b[1] * k,
	a[2] + b[2] * k
];
const dot = (a, b) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
const cross = (a, b) => [
	a[1] * b[2] - a[2] * b[1],
	a[2] * b[0] - a[0] * b[2],
	a[0] * b[1] - a[1] * b[0]
];
const unit = (a) => {
	const l = Math.hypot(...a) || 1;
	return [
		a[0] / l,
		a[1] / l,
		a[2] / l
	];
};
const spin = (v, k, a) => add(add(add([
	0,
	0,
	0
], v, Math.cos(a)), cross(k, v), Math.sin(a)), k, dot(k, v) * (1 - Math.cos(a)));
const polar = (az, el) => [
	Math.cos(el) * Math.sin(az),
	Math.sin(el),
	Math.cos(el) * Math.cos(az)
];
const mix = (a, b, k) => [
	a[0] + (b[0] - a[0]) * k,
	a[1] + (b[1] - a[1]) * k,
	a[2] + (b[2] - a[2]) * k
];
const curve = (a, b, c, n = 8) => Array.from({ length: n + 1 }, (_, i) => {
	const t = i / n;
	return mix(mix(a, b, t), mix(b, c, t), t);
});
const TAU = Math.PI * 2, GOLD = 2.39996;
const seeded = (s) => () => {
	s = s * 16807 % 0x7fffffff;
	return s / 0x7fffffff;
};
const HUE = {
	mid: [
		"#3f6f2c",
		"#5f9038",
		"#c3d796"
	],
	deep: [
		"#2a5a2b",
		"#427a36",
		"#a9c888"
	],
	soft: [
		"#4c7f35",
		"#76a646",
		"#d3e2a4"
	],
	blue: [
		"#33623d",
		"#4c7f48",
		"#b4cc9c"
	],
	grass: [
		"#4c7d31",
		"#79a847",
		"#dfe9b8"
	]
};
/** The outline as a smooth line of points, with its teeth. */
function edge(s) {
	const p = s.out, line = [], at = (i) => p[Math.max(0, Math.min(p.length - 1, i))];
	for (let i = 0; i < p.length - 1; i++) {
		const a = at(i), b = at(i + 1), a0 = a[2] ? a : at(i - 1), b1 = b[2] ? b : at(i + 2);
		for (let k = 0; k < 28; k++) {
			const t = k / 28, t2 = t * t, t3 = t2 * t, h = (j) => (2 * t3 - 3 * t2 + 1) * a[j] + (t3 - 2 * t2 + t) * (b[j] - a0[j]) / 2 + (3 * t2 - 2 * t3) * b[j] + (t3 - t2) * (b1[j] - a[j]) / 2;
			line.push([Math.max(0, h(0)), h(1)]);
		}
	}
	line.push([p[p.length - 1][0], p[p.length - 1][1]]);
	if (!s.teeth) return line;
	const run = [0];
	for (let i = 1; i < line.length; i++) run.push(run[i - 1] + Math.hypot(line[i][0] - line[i - 1][0], line[i][1] - line[i - 1][1]));
	const all = run[run.length - 1], from = s.from ?? .12, fine = [], N = Math.max(300, s.teeth * 14);
	for (let i = 0, j = 0; i <= N; i++) {
		const d = i / N * all;
		while (j < run.length - 2 && run[j + 1] < d) j++;
		const k = (d - run[j]) / (run[j + 1] - run[j] || 1), a = line[j], b = line[j + 1], v = i / N, dx = b[0] - a[0], dy = b[1] - a[1], l = Math.hypot(dx, dy) || 1;
		// A tooth rises slowly and drops fast, so it points to the tip; big ones sit between smaller ones.
		const f = v * s.teeth % 1, n = Math.floor(v * s.teeth), saw = s.blunt ? Math.sin(Math.PI * Math.min(1, f * 1.12)) ** .7 : f < .78 ? f / .78 : (1 - f) / .22;
		const q = saw * (s.bite ?? .02) * (.72 + .4 * (n * 7 % 3) / 2) * Math.min(1, Math.max(0, (v - from) * 6)) * Math.min(1, (1 - v) * 9) * (1 - v * (s.fade ?? 0));
		fine.push([i === N ? 0 : Math.max(0, a[0] + dx * k + dy / l * q), a[1] + dy * k - dx / l * q * .6 + q * .35]);
	}
	return fine;
}
const boxOf = (l) => ({
	x: Math.max(...l.map((p) => p[0])) * 1.03,
	lo: Math.min(...l.map((p) => p[1])) - .012,
	hi: Math.max(...l.map((p) => p[1])) + .012
});
/** Half width of the leaf at a height above the stalk. */
const wide = (l, y) => {
	let m = 0;
	for (let i = 1; i < l.length; i++) if ((l[i - 1][1] - y) * (l[i][1] - y) <= 0) m = Math.max(m, l[i][0]);
	return m;
};
function paint(x, W, H, s, l, b, r) {
	const tall = b.hi - b.lo;
	x.setTransform(W / 2 / b.x, 0, 0, -H / tall, W / 2, H * b.hi / tall);
	x.beginPath();
	l.forEach((p, i) => i ? x.lineTo(p[0], p[1]) : x.moveTo(p[0], p[1]));
	for (let i = l.length - 1; i >= 0; i--) x.lineTo(-l[i][0], l[i][1]);
	x.closePath();
	const [dark, light, vein] = s.hue, g = x.createRadialGradient(0, .3, .02, 0, .35, .95);
	g.addColorStop(0, light);
	g.addColorStop(1, dark);
	x.fillStyle = g;
	x.fill();
	x.save();
	x.clip();
	const size = Math.min(1, b.x * 2.2);
	for (let i = 0; i < 420; i++) {
		const q = (.02 + r() * .09) * size;
		x.fillStyle = r() > .55 ? "rgba(206,226,120,.04)" : "rgba(8,44,22,.045)";
		x.beginPath();
		x.ellipse((r() * 2 - 1) * b.x, b.lo + r() * tall, q, q * .55, r() * 3, 0, TAU);
		x.fill();
	}
	x.lineCap = "round";
	x.lineJoin = "round";
	/** Groove, then the pale vein, both thinner to the end. */
	const rib = (p, w, pale = vein, soft = .3) => {
		for (const [c, k, o] of [
			[
				`rgba(9,40,18,${soft * .42})`,
				5.2,
				.5
			],
			[
				`rgba(9,40,18,${soft * .7})`,
				2.7,
				.3
			],
			[
				pale,
				1,
				0
			]
		]) for (let i = 0; i < p.length - 1; i++) {
			x.strokeStyle = c;
			x.lineWidth = Math.max(.0011, w * k * (1 - .82 * i / p.length));
			x.beginPath();
			x.moveTo(p[i][0], p[i][1] - w * o);
			x.lineTo(p[i + 1][0], p[i + 1][1] - w * o);
			x.stroke();
		}
	};
	/** The fine mesh between the veins: small closed cells, as in a real leaf. */
	const net = (d, a) => {
		x.strokeStyle = a;
		x.lineWidth = d * .075;
		const n = Math.ceil(b.x * 2 / d) + 1, k = Math.ceil(tall / d / .87) + 1, at = Array.from({ length: k + 1 }, (_, j) => Array.from({ length: n + 1 }, (_, i) => [-b.x + (i + (r() - .5) * .5) * d, b.lo + (j * .87 + ((i + j) % 2 ? .3 : 0) + (r() - .5) * .4) * d]));
		x.beginPath();
		for (let j = 0; j < k; j++) for (let i = 0; i < n; i++) {
			x.moveTo(at[j][i][0], at[j][i][1]);
			x.lineTo(at[j][i + 1][0], at[j][i + 1][1]);
			if ((i + j) % 2) {
				x.moveTo(at[j][i][0], at[j][i][1]);
				x.lineTo(at[j + 1][i][0], at[j + 1][i][1]);
			}
		}
		x.stroke();
	};
	if (s.blades) {
		// grasses: many veins side by side
		for (let i = -s.blades; i <= s.blades; i++) if (i) {
			const k = i / s.blades;
			x.strokeStyle = i % 3 ? "rgba(200,222,150,.2)" : "rgba(214,232,168,.42)";
			x.lineWidth = b.x * (i % 3 ? .018 : .026);
			x.beginPath();
			for (let j = 0; j <= 30; j++) {
				const y = j / 30, q = k * Math.max(wide(l, y), .004) * .98;
				j ? x.lineTo(q, y) : x.moveTo(q, y);
			}
			x.stroke();
			x.strokeStyle = "rgba(12,48,20,.16)";
			x.lineWidth *= 1.3;
			x.translate(b.x * .022, 0);
			x.stroke();
			x.translate(-b.x * .022, 0);
		}
		rib([
			[
				0,
				b.lo,
				0
			],
			[
				0,
				.3,
				0
			],
			[
				0,
				.6,
				0
			],
			[
				0,
				.85,
				0
			],
			[
				0,
				1,
				0
			]
		], b.x * (s.rib ?? .1), vein, .5);
	} else if (s.rays) {
		// veins spreading from the stalk
		net(.034, `${vein}26`);
		for (const [a, len] of s.rays) for (const m of a ? [-1, 1] : [1]) {
			const u = [
				Math.sin(a) * m,
				Math.cos(a),
				0
			];
			for (let i = 1; i < s.veins; i++) for (const h of [-1, 1]) {
				const p = (i + (h > 0 ? .4 : 0)) / s.veins * len, q = len * .42 * (1 - i / s.veins * .72), c = a * m + h * .85, e = add([
					0,
					0,
					0
				], u, p);
				rib(curve(e, add(e, [
					Math.sin(c),
					Math.cos(c),
					0
				], q * .55), add(add(e, [
					Math.sin(c),
					Math.cos(c),
					0
				], q), u, q * .4), 7), .0062, vein, .2);
			}
			rib(Array.from({ length: 9 }, (_, i) => add([
				0,
				0,
				0
			], u, i / 8 * len)), .0105);
		}
	} else {
		net(.03 * Math.max(.5, size), `${vein}26`);
		for (let i = 1; i < s.veins; i++) for (const h of [-1, 1]) {
			const y = Math.max(.02, (i + (h > 0 ? .35 : -.1)) / s.veins * .94), e = Math.min(1, y + s.rise * (1 - y * .35)), w = wide(l, e);
			rib(curve([
				0,
				y,
				0
			], [
				h * w * .6,
				y + (e - y) * .3,
				0
			], [
				h * w * .97,
				e + .01,
				0
			], 8), .0046 * (.55 + size * .45));
		}
		rib(Array.from({ length: 11 }, (_, i) => [
			0,
			i / 10,
			0
		]), s.rib ?? .012);
	}
	x.restore();
	x.strokeStyle = "rgba(196,216,140,.35)";
	x.lineWidth = .006 * size;
	x.stroke();
}
/* ---------- geometry ---------- */
/** What a surface is made of; the shader gives each its own grain, shine and light passing through. */
const STEMMY = 0, LEAFY = 1, SMOOTH = 2, SOIL = 3, SOFT = 4, BARKY = 5, PETAL = 6, PEEL = 7, SHADOW = 9;
const FLOATS = 17;
class Mesh {
	v = [];
	i = [];
	kind = STEMMY;
	line;
	box;
	/** How far the wind moves the stem at a point: nothing at the soil, or at the cut end of a branch. */
	sway = (p) => Math.max(0, p[1]) * .72;
	/** The part being made: where it hangs on, how far it reaches, which way it nods, and its own timing. */
	part = null;
	leafRows = [];
	constructor(shape) {
		this.line = edge(shape);
		this.box = boxOf(this.line);
	}
	put(p, n, u, w, c) {
		const q = this.part, f = q ? Math.min(1.2, Math.hypot(p[0] - q.at[0], p[1] - q.at[1], p[2] - q.at[2]) / q.far) ** 2 * q.far : 0;
		this.v.push(...p, ...n, u, w, ...c, this.kind, q ? this.sway(q.at) : this.sway(p), q?.beat ?? 0, ...q ? add([
			0,
			0,
			0
		], q.way, f) : [
			0,
			0,
			0
		]);
	}
	grid(rows, uv, c) {
		const R = rows.length, C = rows[0].length, first = this.v.length / FLOATS;
		rows.forEach((row, i) => row.forEach((p, j) => {
			const a = rows[Math.min(R - 1, i + 1)][j], b = rows[Math.max(0, i - 1)][j], round = Math.hypot(row[0][0] - row[C - 1][0], row[0][1] - row[C - 1][1], row[0][2] - row[C - 1][2]) < 1e-6 && C > 4;
			const d = j === C - 1 ? round ? row[1] : row[j] : row[j + 1], e = j ? row[j - 1] : round ? row[C - 2] : row[0];
			let n = cross(add(d, e, -1), add(a, b, -1));
			if (Math.hypot(...n) < 1e-9) {
				const k = i ? i - 1 : 1, o = rows[k][0], z = rows[k][Math.floor(C / 2)], mid = mix(o, z, .5);
				n = add(p, mid, -1);
			}
			this.put(p, unit(n), uv ? j / (C - 1) : 0, uv ? 1 - i / (R - 1) : 0, c(i, j));
			if (i < R - 1 && j < C - 1) {
				const q = first + i * C + j;
				this.i.push(q, q + 1, q + C, q + 1, q + C + 1, q + C);
			}
		}));
	}
	tube(pts, r, col, kind = STEMMY, S = 8) {
		this.kind = kind;
		const n = pts.length - 1, w = typeof r === "function" ? r : (v) => r[0] + (r[1] - r[0]) * v;
		let s = null;
		this.grid(pts.map((p, i) => {
			const t = unit(add(pts[Math.min(n, i + 1)], pts[Math.max(0, i - 1)], -1));
			s = unit(s ? add(s, t, -dot(s, t)) : cross(t, Math.abs(t[1]) > .9 ? [
				1,
				0,
				0
			] : [
				0,
				1,
				0
			]));
			const q = cross(s, t), k = w(i / n);
			return Array.from({ length: S + 1 }, (_, j) => {
				const a = -(j % S) / S * TAU;
				return add(add(p, s, Math.cos(a) * k), q, Math.sin(a) * k);
			});
		}), false, (i) => typeof col === "function" ? col(i / n) : col);
	}
	/** Round things: fruit, bolls, grains. `shape` is the radius from one end (0) to the other (1); `lift` moves a ring along the axis. */
	round(at, h, shape, col, o = {}) {
		const { axis = [
			0,
			1,
			0
		], S = 18, R = 14, kind = SMOOTH, lift = (v) => v } = o, s = unit(cross(axis, Math.abs(axis[1]) > .9 ? [
			0,
			0,
			1
		] : [
			0,
			1,
			0
		])), q = cross(s, axis);
		this.kind = kind;
		this.grid(Array.from({ length: R + 1 }, (_, i) => Array.from({ length: S + 1 }, (_, j) => {
			const a = -(j % S) / S * TAU, v = (1 - Math.cos(i / R * Math.PI)) / 2, k = i % R ? Math.max(4e-4, shape(v, a)) : 0;
			return add(add(add(at, axis, lift(v) * h), s, Math.cos(a) * k), q, Math.sin(a) * k);
		})), false, (i, j) => col((1 - Math.cos(i / R * Math.PI)) / 2, j / S));
	}
	/** A thin sheet that bends as it goes: a leaf with its picture, or a coloured petal. `t` is the way it points, `side` its right hand. */
	sheet(p, t, side, L, half, back, uv, col, o) {
		const { droop = 1, fold = .2, wave = .05, bend = 1, n = 10, m = 6 } = o, rows = [], beat = p[0] * 7 + p[2] * 5 + p[1] * 3, W = half(.5) * 2 || .1;
		p = add(p, t, -back);
		let gone = -back;
		for (let i = 0; i <= n; i++) {
			const up = unit(cross(side, t)), v = i / n;
			rows.push(Array.from({ length: m + 1 }, (_, j) => {
				const x = j / m * 2 - 1, h = half(v);
				return add(add(p, side, x * h), up, h * (Math.abs(x) * fold * 1.6 - x * x * fold) + Math.sin(v * 12 + x * 2.6 + beat * 9) * wave * W * x * x * (.4 + v));
			}));
			if (gone >= 0) t = unit(spin(t, side, -droop / n * (.4 + bend * 1.2 * v)));
			p = add(p, t, L / n);
			gone += L / n;
		}
		this.grid(rows, uv, (i) => typeof col === "function" ? col(i / n) : col);
		return rows;
	}
	petal(at, az, el, L, W, col, o = {}) {
		this.kind = o.kind ?? PETAL;
		this.sheet(at, polar(az, el), [
			-Math.cos(az),
			0,
			Math.sin(az)
		], L, (v) => Math.max(6e-4, W / 2 * Math.sin(Math.PI * Math.min(1, .06 + .94 * v ** (o.tip ?? .8))) ** .7), 0, false, col, {
			n: 6,
			m: 4,
			wave: .03,
			...o
		});
	}
	/** One leaf on its own stalk, nodding at its own time. L runs from the stalk to the tip. */
	leaf(at, az, el, L, o = {}) {
		let t = polar(az, el), p = at;
		const { stalk = 0, tint = 1 } = o, side = spin([
			-Math.cos(az),
			0,
			Math.sin(az)
		], t, o.roll ?? 0), own = !this.part;
		if (own) this.part = {
			at,
			far: stalk + L,
			way: unit(cross(side, t)),
			beat: at[0] * 13.7 + at[1] * 9.1 + az * 1.7
		};
		if (stalk) {
			const pts = [p];
			for (let k = 0; k < 5; k++) {
				t = unit(spin(t, side, -.05));
				p = add(p, t, stalk / 5);
				pts.push(p);
			}
			this.tube([...pts, add(p, t, L * .025)], [Math.max(.006, L * .021), Math.max(.0045, L * .015)], [
				.46,
				.58,
				.27
			], STEMMY, 6);
		}
		this.blade(p, t, side, L, tint, o);
		if (own) this.part = null;
	}
	blade(p, t, side, L, tint, o = {}) {
		const b = this.box;
		this.kind = LEAFY;
		this.leafRows = this.sheet(p, t, side, (b.hi - b.lo) * L, () => b.x * L, -b.lo * L, true, [
			tint,
			tint,
			tint * .96
		], o);
	}
	/** Leaflets in pairs along one stalk: tomato, potato, strawberry. pairs: place along, size, angle. */
	pinnate(at, az, el, L, pairs, end, o = {}) {
		let t = polar(az, el), p = at;
		const { droop = .8, tint = 1, stalk = 0 } = o, side = [
			-Math.cos(az),
			0,
			Math.sin(az)
		], pts = [p], ways = [t], N = 12;
		this.part = {
			at,
			far: L * 1.25 + stalk,
			way: unit(cross(side, t)),
			beat: at[0] * 13.7 + at[1] * 9.1 + az * 1.7
		};
		for (let k = 0; k < N; k++) {
			t = unit(spin(t, side, -droop / N * (.4 + k / N)));
			p = add(p, t, (L + stalk) / N);
			pts.push(p);
			ways.push(t);
		}
		this.tube(pts, [L * .017, L * .008], [
			.44,
			.56,
			.26
		], STEMMY, 6);
		for (const [f, s, a] of pairs) for (const h of [-1, 1]) {
			const k = Math.min(N, Math.round((stalk + f * L) / (stalk + L) * N) + (h > 0 && f < .95 && s > .15 ? 1 : 0)), w = ways[k], up = unit(cross(side, w)), d = unit(add(add([
				0,
				0,
				0
			], w, Math.cos(a)), side, h * Math.sin(a))), q = add(pts[k], d, L * .035);
			this.tube([pts[k], q], [L * .007, L * .006], [
				.44,
				.56,
				.26
			], STEMMY, 5);
			this.blade(q, unit(add(d, up, .12)), unit(cross(d, up)), s * L, tint * (.95 + k % 3 * .05), {
				fold: .16,
				wave: .06,
				n: s < .15 ? 4 : 7,
				m: 4,
				...o,
				droop: .55 + s,
				stalk: 0
			});
		}
		const up = unit(cross(side, t));
		this.blade(p, unit(add(t, up, .1)), side, end * L, tint, {
			fold: .16,
			wave: .06,
			n: 8,
			m: 6,
			...o,
			droop: .6,
			stalk: 0
		});
		this.part = null;
	}
	/** Something hanging: it swings from `at` like a small weight. */
	hang(at, far, make) {
		this.part = {
			at,
			far,
			way: [
				.8,
				0,
				.6
			],
			beat: at[0] * 17 + at[1] * 5
		};
		make();
		this.part = null;
	}
}
/** Sinks the top (and a little of the bottom) of a fruit where the stalk goes in. */
const dimple = (top, w = .16, low = 0) => (v) => v - (v > .5 ? top : -low) * Math.exp(-4 * v * (1 - v) / w);
const ball = (r) => (v) => r * Math.sqrt(Math.max(0, 1 - (2 * v - 1) ** 2));
const STEM = [
	.4,
	.52,
	.24
], WOOD = [
	.4,
	.31,
	.23
], GREEN = [
	.33,
	.49,
	.19
];
function soil(m, r, w = .5) {
	const bump = (x, z) => Math.sin(x * 19 + z * 7) * .011 + Math.sin(z * 23 - x * 11) * .009 + Math.sin(x * 41 + z * 37) * .005, high = (d) => -.012 - .115 * Math.min(1, d) ** 3.2;
	m.kind = SOIL;
	m.grid(Array.from({ length: 19 }, (_, i) => Array.from({ length: 57 }, (_, j) => {
		const a = -(j % 56) / 56 * TAU, d = i / 18, k = w * d * (1 + .05 * Math.sin(a * 3 + 1) + .035 * Math.sin(a * 7)), x = Math.cos(a) * k, z = Math.sin(a) * k;
		return [
			x,
			i === 18 ? -.135 : high(d) + bump(x, z) * (1 - d * .4),
			z
		];
	})).reverse(), false, () => [
		.3,
		.205,
		.135
	]);
	for (let i = 0; i < 70; i++) {
		const a = i * GOLD, d = Math.sqrt(r()) * .93, s = .008 + r() ** 2 * .026, k = .85 + r() * .4, x = Math.sin(a) * d * w, z = Math.cos(a) * d * w;
		m.round([
			x,
			high(d) + bump(x, z) - s * .5,
			z
		], s * 1.4, (v, q) => ball(s)(v) * (1 + .22 * Math.sin(q * 2 + i) + .14 * Math.sin(q * 5 + v * 7)), () => [
			.31 * k,
			.215 * k,
			.145 * k
		], {
			S: 8,
			R: 5,
			kind: SOIL
		});
	}
}
/** Where the ground is: a soft shadow is caught here and nothing else is drawn. */
function ground(m, y = -.135, w = 1.5) {
	m.kind = SHADOW;
	const k = m.sway;
	m.sway = () => 0;
	m.grid([[[
		-w,
		y,
		w
	], [
		w,
		y,
		w
	]], [[
		-w,
		y,
		-w
	], [
		w,
		y,
		-w
	]]], false, () => [
		0,
		0,
		0
	]);
	m.sway = k;
}
const LIMB = [
	[
		-.66,
		.52,
		-.05
	],
	[
		-.12,
		1,
		0
	],
	[
		.6,
		1.1,
		.05
	]
], limb = (t) => curve(...LIMB, 40)[Math.round(Math.min(1, Math.max(0, t)) * 40)];
/** A cut fruiting branch. Leaves keep clear of the fruit, so both can be seen. */
function branch(m, r, n, L, fruit, o) {
	m.sway = (p) => Math.min(1, Math.max(0, (p[0] + .6) / 1.25)) * .8;
	m.tube(curve(...LIMB, 18), (v) => .036 - v * .024 + (Math.sin(v * 46) > .86 ? .004 : 0), (v) => mix(WOOD, [
		.43,
		.42,
		.25
	], Math.max(0, v * 1.5 - .7)), BARKY, 10);
	for (let k = 0; k < n; k++) {
		const t = .1 + k / (n - 1) * .9, near = fruit.some((f) => Math.abs(f - t) < .1), a = k * GOLD + (r() - .5) * .5;
		let az = Math.sin(a) * 1.45 + (k % 4 === 3 ? Math.PI : 0), el = .1 + Math.cos(a) * .6 + r() * .2;
		if (near && Math.abs(az) < 1.5) {
			el = .55 + r() * .4;
			az *= 1.35;
		}
		if (k === n - 1) {
			az = 1.35;
			el = .3;
		}
		m.leaf(limb(t), az, el, L * (.78 + r() * .34), {
			stalk: L * .24,
			tint: .84 + r() * .3,
			...o
		});
	}
}
function drop(m, t, len, side, make, thick = .0075) {
	const a = limb(t), b = [
		a[0] + side,
		a[1] - len,
		a[2] + .16
	];
	m.hang(a, len + .3, () => {
		m.tube(curve(a, [
			b[0],
			a[1] - len * .25,
			b[2]
		], b, 8), [thick * 1.25, thick], [
			.41,
			.45,
			.23
		], STEMMY, 7);
		make(b);
	});
}
const sepals = (m, at, n, L, W, el, col = GREEN, droop = .8) => {
	for (let k = 0; k < n; k++) m.petal(at, k / n * TAU + .3, el, L, W, col, {
		droop,
		tip: .6,
		kind: PETAL
	});
};
const POTATO = [
	[
		.2,
		.26,
		1.2
	],
	[
		.32,
		.075,
		1.25
	],
	[
		.45,
		.33,
		1.12
	],
	[
		.58,
		.085,
		1.2
	],
	[
		.72,
		.38,
		1
	],
	[
		.84,
		.08,
		1.1
	]
];
const TOMATO = [
	[
		.18,
		.3,
		1.25
	],
	[
		.31,
		.1,
		1.2
	],
	[
		.44,
		.38,
		1.12
	],
	[
		.58,
		.11,
		1.1
	],
	[
		.72,
		.4,
		.98
	],
	[
		.86,
		.13,
		.9
	]
];
const grass = (col, r) => (m) => {
	m.sway = () => 0;
	m.tube(curve([
		-.62,
		.1,
		0
	], [
		-.6,
		.5,
		0
	], [
		-.6,
		.86,
		0
	], 8), [r * 1.25, r], col, STEMMY, 14);
	m.leaf([
		-.6,
		.82,
		0
	], Math.PI / 2, .98, 1.62, {
		droop: 1.05,
		fold: .22,
		wave: .02,
		roll: -.95,
		n: 40,
		m: 10,
		bend: .5
	});
};
const KINDS = {
	Rice: {
		size: 1.02,
		look: .62,
		tilt: .16,
		span: 1.3,
		one: grass([
			.52,
			.64,
			.3
		], .03),
		leaf: {
			out: [
				[
					.018,
					0,
					1
				],
				[.031, .12],
				[.034, .35],
				[.028, .65],
				[.014, .9],
				[
					0,
					1,
					1
				]
			],
			veins: 0,
			rise: 0,
			blades: 9,
			rib: .09,
			hue: HUE.grass
		},
		grow: (m, r) => {
			soil(m, r, .44);
			for (let k = 0; k < 17; k++) {
				const a = k * GOLD, d = polar(a, Math.PI / 2 - .05 - r() * .2), foot = [
					Math.sin(a) * .085 * Math.sqrt(k / 17),
					-.02,
					Math.cos(a) * .085 * Math.sqrt(k / 17)
				], h = .6 + r() * .26, top = add(foot, d, h);
				m.tube([
					foot,
					add(foot, d, h * .35),
					add(foot, d, h * .7),
					top
				], [.0155, .0075], [
					.47,
					.6,
					.27
				]);
				for (let j = 0; j < 3; j++) m.leaf(add(foot, d, h * (.3 + j * .27)), a + (j % 2 ? 2.8 : 0) + (r() - .5), 1.3 - r() * .22 - j * .06, .56 + r() * .26, {
					droop: .75 + r() * 1.1,
					fold: .45,
					wave: 0,
					bend: 1.6,
					tint: .84 + r() * .32,
					n: 11,
					m: 2
				});
				if (k % 2 === 0) {
					// the ear bends over with its grain
					const out = polar(a, 0), arc = curve(top, add(top, d, .3), add(add(top, d, .15), out, .23 + r() * .07), 14);
					m.part = {
						at: top,
						far: .5,
						way: [
							0,
							1,
							0
						],
						beat: k * 2.3
					};
					m.tube(arc, [.0055, .0022], [
						.64,
						.63,
						.32
					], STEMMY, 5);
					for (let g = 0; g < 54; g++) {
						const q = arc[4 + Math.floor(g / 54 * 10.9)], e = polar(g * GOLD, -.95), k2 = .85 + r() * .25;
						m.round(add(q, e, .008 + r() * .034), .031, (v) => .0076 * Math.sin(Math.PI * v) ** .75, () => [
							.82 * k2,
							.67 * k2,
							.33 * k2
						], {
							axis: unit(add(e, [
								0,
								-1.1,
								0
							])),
							S: 6,
							R: 4,
							kind: SOFT
						});
					}
					m.part = null;
				}
			}
		}
	},
	Cotton: {
		size: 1.04,
		tilt: .34,
		look: .6,
		span: 1.25,
		leaf: {
			out: [
				[
					0,
					0,
					1
				],
				[.03, -.1],
				[.13, -.22],
				[.29, -.25],
				[.44, -.21],
				[.535, -.08],
				[.585, .08],
				[.66, .24],
				[.75, .35],
				[
					.88,
					.46,
					1
				],
				[.68, .42],
				[.5, .37],
				[.375, .41],
				[.335, .53],
				[.27, .68],
				[.15, .83],
				[.055, .93],
				[
					0,
					1,
					1
				]
			],
			veins: 6,
			rise: 0,
			rays: [
				[0, 1],
				[1.09, .98],
				[2.05, .44]
			],
			hue: HUE.mid
		},
		grow: (m, r) => {
			soil(m, r);
			m.tube(curve([
				0,
				-.03,
				0
			], [
				.03,
				.55,
				.02
			], [
				0,
				1.08,
				0
			], 14), [.029, .011], (v) => mix([
				.47,
				.33,
				.22
			], [
				.45,
				.5,
				.26
			], v * v), BARKY, 10);
			const open = [
				[.35, .6],
				[2.75, .5],
				[4.35, .76],
				[5.75, .4]
			];
			for (let k = 0; k < 21; k++) {
				const v = k / 20, h = .17 + v * .9, a = k * GOLD, L = .34 - Math.abs(v - .32) * .24, clash = open.some(([b, y]) => Math.abs(y - h) < .12 && Math.cos(b - a) > .75);
				m.leaf([
					0,
					h,
					0
				], a + (clash ? .8 : 0), .32 + v * .4, L, {
					stalk: .3 - v * .19,
					droop: 1.15,
					fold: .12,
					wave: .05,
					tint: .84 + r() * .32,
					n: 9,
					m: 8
				});
			}
			for (const [a, h] of open) {
				const e = polar(a, .3), p = add([
					0,
					h,
					0
				], e, .37);
				m.part = {
					at: [
						0,
						h,
						0
					],
					far: .5,
					way: [
						0,
						1,
						0
					],
					beat: a * 3
				};
				m.tube(curve([
					0,
					h,
					0
				], add([
					0,
					h + .05,
					0
				], e, .2), p, 6), [.011, .0075], [
					.47,
					.4,
					.24
				]);
				for (let q = 0; q < 5; q++) {
					const z = q / 5 * TAU + a, d = polar(z, .55);
					m.petal(p, z + .63, .12, .125, .05, [
						.43,
						.3,
						.18
					], {
						droop: -.5,
						tip: .55,
						kind: BARKY
					});
					m.round(add(p, d, .008), .1, (v, w) => .046 * Math.sin(Math.PI * v) ** .5 * (1 + .1 * Math.sin(w * 3 + v * 11 + q) + .06 * Math.sin(w * 7 - v * 17)), () => [
						.97,
						.955,
						.91
					], {
						axis: d,
						S: 18,
						R: 14,
						kind: SOFT
					});
				}
				m.part = null;
			}
			for (const [a, h] of [[1.55, .88], [3.4, .93]]) {
				const e = polar(a, .5), p = add([
					0,
					h,
					0
				], e, .22);
				m.part = {
					at: [
						0,
						h,
						0
					],
					far: .35,
					way: [
						0,
						1,
						0
					],
					beat: a
				};
				m.tube([[
					0,
					h,
					0
				], p], [.009, .007], STEM);
				m.round(p, .115, (v) => .042 * Math.sin(Math.PI * v ** .75) ** .8, () => [
					.36,
					.54,
					.2
				], { axis: e });
				for (let q = 0; q < 3; q++) for (const s of [
					-.3,
					0,
					.3
				]) m.petal(p, q / 3 * TAU + s, .75 - Math.abs(s), .1, .026, [
					.36,
					.52,
					.22
				], {
					droop: -.5,
					tip: .5
				});
				m.part = null;
			}
		}
	},
	Tomato: {
		size: .95,
		look: .7,
		span: 1.4,
		one: (m) => {
			m.sway = () => 0;
			m.pinnate([
				0,
				0,
				0
			], 0, Math.PI / 2 - .1, 1.05, TOMATO, .42, {
				droop: .25,
				wave: .015,
				n: 18,
				m: 12
			});
		},
		leaf: {
			out: [
				[0, 0],
				[.1, -.005],
				[.27, .07],
				[.315, .22],
				[.27, .42],
				[.19, .64],
				[.08, .86],
				[
					0,
					1,
					1
				]
			],
			teeth: 5,
			bite: .1,
			from: .04,
			fade: .75,
			veins: 7,
			rise: .17,
			hue: HUE.mid
		},
		grow: (m, r) => {
			soil(m, r);
			const s0 = m.sway;
			m.sway = () => 0;
			m.tube([
				[
					.055,
					-.05,
					-.05
				],
				[
					.05,
					.7,
					-.055
				],
				[
					.045,
					1.42,
					-.05
				]
			], [.0125, .011], [
				.62,
				.5,
				.33
			], BARKY);
			m.sway = s0;
			m.tube(curve([
				0,
				-.03,
				0
			], [
				-.045,
				.7,
				.03
			], [
				.02,
				1.34,
				0
			], 16), [.026, .009], STEM, STEMMY, 10);
			const truss = [
				[.45, .5],
				[2.75, .74],
				[-.7, .93]
			];
			for (let k = 0; k < 17; k++) {
				const v = k / 16, h = .15 + v * 1.17, a = k * GOLD, clash = truss.some(([b, y]) => Math.abs(y - .1 - h) < .15 && Math.cos(b - a) > .6);
				m.pinnate([
					-.02 * Math.sin(v * 3),
					h,
					.012
				], a + (clash ? 1.1 : 0), .55 + v * .45, .46 - Math.abs(v - .35) * .34, TOMATO, .42, {
					droop: 1.15,
					tint: .84 + r() * .3
				});
			}
			truss.forEach(([a, h], j) => m.hang([
				0,
				h,
				0
			], .5, () => {
				const e = polar(a, 0), arc = curve([
					0,
					h,
					0
				], add([
					0,
					h + .07,
					0
				], e, .17), add([
					0,
					h - .24,
					0
				], e, .25), 10);
				m.tube(arc, [.009, .005], STEM);
				for (let k = 0; k < 5; k++) {
					const q = arc[4 + k + (k > 3 ? 1 : 0)] ?? arc[10], out = polar(a + (k % 2 ? 1.3 : -1.3) * (k === 4 ? 0 : 1), 0), s = .056 + r() * .012 - k * .003, top = add(add(q, out, .045), [
						0,
						-.03,
						0
					]), ripe = 1 - k * .27 - j * .33, c = ripe > .5 ? [
						.78,
						.13,
						.07
					] : ripe > .15 ? [
						.83,
						.42,
						.12
					] : [
						.5,
						.62,
						.2
					];
					m.tube(curve(q, add(q, out, .04), top, 4), [.005, .0045], STEM);
					m.round(add(top, [
						0,
						-s * 1.72,
						0
					]), s * 1.8, (v, z) => ball(s)(v) * (1 + .022 * Math.cos(z * 5) * v), (v) => mix(c, [
						.55,
						.6,
						.2
					], ripe > .5 ? Math.max(0, v - .86) * 2 : v * .25), {
						S: 26,
						R: 18,
						lift: dimple(.09)
					});
					sepals(m, add(top, [
						0,
						.002,
						0
					]), 5, s * 1.05, .017, -.1, GREEN, .5);
				}
			}));
		}
	},
	Potato: {
		size: 1.02,
		look: .4,
		tilt: .3,
		span: 1.15,
		one: (m) => {
			m.sway = () => 0;
			m.pinnate([
				0,
				0,
				0
			], 0, Math.PI / 2 - .1, 1.02, POTATO, .42, {
				droop: .25,
				wave: .015,
				n: 18,
				m: 12
			});
		},
		leaf: {
			out: [
				[0, 0],
				[.09, -.03],
				[.25, .05],
				[.335, .23],
				[.325, .43],
				[.24, .65],
				[.11, .85],
				[.035, .95],
				[
					0,
					1,
					1
				]
			],
			veins: 8,
			rise: .15,
			hue: HUE.deep
		},
		grow: (m, r) => {
			soil(m, r, .56);
			for (let s = 0; s < 6; s++) {
				const a = s * TAU / 6 + .3, d = polar(a, 1.12), h = .56 + r() * .16, foot = [
					Math.sin(a) * .05,
					-.03,
					Math.cos(a) * .05
				], top = add(foot, d, h), path = curve(foot, [
					Math.sin(a) * .06,
					h * .5,
					Math.cos(a) * .06
				], top, 12);
				m.tube(path, [.02, .009], STEM, STEMMY, 8);
				for (let k = 0; k < 6; k++) m.pinnate(path[2 + k * 2], a + (k % 2 ? 1 : -1) * (1.35 - k * .16) + (r() - .5) * .4, .55 + k * .1, .36 - k * .018, POTATO, .42, {
					droop: 1.05,
					tint: .84 + r() * .3
				});
				if (s % 2 === 0) {
					m.part = {
						at: top,
						far: .3,
						way: [
							.6,
							0,
							.8
						],
						beat: s
					};
					const c = add(top, [
						0,
						1,
						0
					], .13);
					m.tube([top, c], [.007, .005], STEM);
					for (let q = 0; q < 4; q++) {
						const e = polar(q * 1.6 + s, .5), p = add(c, e, .055);
						m.tube([c, p], [.004, .0035], STEM, STEMMY, 5);
						for (let z = 0; z < 5; z++) m.petal(p, z / 5 * TAU + q, .22, .044, .042, (v) => mix([
							.86,
							.8,
							.93
						], [
							.97,
							.95,
							.98
						], v), {
							droop: .5,
							tip: .75,
							wave: 0
						});
						m.round(p, .026, (v) => .0085 * (1 - v * .55), () => [
							.93,
							.7,
							.12
						], {
							S: 8,
							R: 5,
							kind: SOFT
						});
					}
					m.part = null;
				}
			}
			m.sway = () => 0;
			for (const [x, z, s, e] of [
				[
					.36,
					.29,
					.066,
					.3
				],
				[
					.22,
					.42,
					.052,
					1.2
				],
				[
					-.4,
					.27,
					.058,
					-.5
				]
			]) m.round([
				x - s * Math.cos(e),
				-.075,
				z + s * Math.sin(e)
			], s * 2.1, (v, q) => .78 * ball(s)(v) * (1 + .05 * Math.sin(q * 2 + s * 90) + .03 * Math.sin(q * 5 + v * 9)), () => [
				.7,
				.54,
				.33
			], {
				axis: [
					Math.cos(e),
					0,
					-Math.sin(e)
				],
				S: 24,
				R: 16,
				kind: PEEL
			});
		}
	},
	"Corn_(maize)": {
		size: .84,
		look: .82,
		tilt: .12,
		span: 1.5,
		one: grass([
			.5,
			.63,
			.29
		], .05),
		leaf: {
			out: [
				[
					.034,
					0,
					1
				],
				[.05, .08],
				[.058, .3],
				[.051, .58],
				[.03, .84],
				[.01, .96],
				[
					0,
					1,
					1
				]
			],
			veins: 0,
			rise: 0,
			blades: 13,
			rib: .1,
			hue: HUE.grass
		},
		grow: (m, r) => {
			soil(m, r, .44);
			const node = (k) => .1 + k * .137, x = (h) => Math.sin(h * 1.6) * .018;
			m.tube(Array.from({ length: 34 }, (_, i) => {
				const h = -.04 + i / 33 * 1.62;
				return [
					x(h),
					h,
					0
				];
			}), (v) => {
				const h = v * 1.62 - .04, f = ((h - .1) / .137 % 1 + 1) % 1;
				return (.037 - v * .024) * (h > .1 && h < 1.4 ? 1 + .2 * (1 - f) : 1);
			}, (v) => mix([
				.45,
				.58,
				.25
			], [
				.53,
				.64,
				.31
			], v), STEMMY, 14);
			for (let q = 0; q < 9; q++) {
				const a = q / 9 * TAU, e = polar(a, 0);
				m.tube(curve([
					Math.sin(a) * .03,
					.06,
					Math.cos(a) * .03
				], add([
					0,
					.04,
					0
				], e, .075), add([
					0,
					-.05,
					0
				], e, .1), 4), [.0075, .005], [
					.5,
					.44,
					.24
				], STEMMY, 6);
			}
			for (let k = 0; k < 11; k++) {
				const h = node(k), up = k / 10;
				m.leaf([
					x(h),
					h,
					0
				], k % 2 * Math.PI + 1.35 + (r() - .5) * .45, .92 + up * .3, .8 - Math.abs(k - 5) * .058, {
					droop: 1.95 - up * .55 + r() * .4,
					fold: .34,
					wave: .1,
					bend: 1.3,
					tint: .86 + r() * .28,
					n: 18,
					m: 4
				});
			}
			for (const [k, a, s] of [[
				4,
				2.5,
				.94
			], [
				5,
				-.35,
				1.06
			]]) {
				const h = node(k), e = polar(a, 1.13), p = add([
					x(h),
					h - .02,
					0
				], polar(a, 0), .03);
				m.part = {
					at: p,
					far: .9,
					way: polar(a, 0),
					beat: k
				};
				m.round(p, .37 * s, (v) => .056 * s * Math.sin(Math.PI * Math.min(1, .16 + v * .82)) ** .6, (v, z) => mix([
					.45,
					.6,
					.25
				], [
					.63,
					.72,
					.38
				], v * .8 + .1 * Math.sin(z * 60)), {
					axis: e,
					S: 28,
					R: 18,
					kind: STEMMY
				});
				for (let q = 0; q < 4; q++) {
					const w = a + (q - 1.5) * 1.5;
					m.petal(add(p, polar(w, 0), .034), w, 1.25, .36 * s, .085, (v) => mix([
						.42,
						.58,
						.23
					], [
						.6,
						.7,
						.35
					], v), {
						droop: .12 + q * .06,
						tip: .72,
						kind: LEAFY + 5,
						fold: -.2,
						n: 8
					});
				}
				const tip = add(p, e, .345 * s);
				for (let q = 0; q < 22; q++) {
					const d = polar(a + (r() - .5) * 3, -.3 - r() * .5);
					m.tube(curve(tip, add(tip, e, .07), add(add(tip, e, .035), d, .06 + r() * .06), 5), [.0024, .0012], mix([
						.76,
						.62,
						.3
					], [
						.5,
						.24,
						.13
					], r()), SOFT, 4);
				}
				m.part = null;
			}
			const s = [
				x(1.56),
				1.56,
				0
			];
			m.part = {
				at: s,
				far: .5,
				way: [
					.8,
					0,
					.6
				],
				beat: 1
			};
			for (let q = 0; q < 12; q++) {
				const d = polar(q * GOLD, q ? .72 + r() * .45 : 1.52), c = curve(s, add(s, d, .16), add(add(s, d, .3), [
					0,
					q ? -.035 : 0,
					0
				]), 8);
				m.tube(c, [.0055, .0018], [
					.68,
					.64,
					.34
				], STEMMY, 5);
				for (let g = 0; g < 18; g++) {
					const at = c[2 + Math.floor(g / 18 * 6.9)];
					m.round(at, .025, (v) => .0056 * Math.sin(Math.PI * v), () => mix([
						.76,
						.66,
						.35
					], [
						.65,
						.58,
						.33
					], r()), {
						axis: unit(add(polar(g * GOLD, -.2), d, .9)),
						S: 5,
						R: 3,
						kind: SOFT
					});
				}
			}
			m.part = null;
		}
	},
	"Pepper,_bell": {
		size: 1.08,
		look: .42,
		tilt: .22,
		span: 1.1,
		leaf: {
			out: [
				[0, 0],
				[.06, .03],
				[.2, .12],
				[.295, .28],
				[.29, .44],
				[.2, .62],
				[.085, .81],
				[.028, .92],
				[
					0,
					1,
					1
				]
			],
			veins: 8,
			rise: .15,
			hue: HUE.deep
		},
		grow: (m, r) => {
			soil(m, r);
			m.tube(curve([
				0,
				-.03,
				0
			], [
				.015,
				.25,
				0
			], [
				0,
				.46,
				0
			], 8), [.027, .019], (v) => mix([
				.42,
				.44,
				.24
			], STEM, v), STEMMY, 10);
			const fruit = [
				[.2, .6],
				[2.2, .55],
				[-1.35, .58],
				[3.9, .6]
			];
			for (let b = 0; b < 5; b++) {
				const a = b * TAU / 5 + .7, path = curve([
					0,
					.45,
					0
				], add([
					0,
					.56,
					0
				], polar(a, .4), .17), add([
					0,
					.47,
					0
				], polar(a, .95), .5), 9);
				m.tube(path, [.016, .006], STEM);
				for (let k = 0; k < 8; k++) {
					const az = a + (k % 2 ? 1 : -1) * (1.35 - k * .1) + (r() - .5) * .5, hide = fruit.some(([f]) => Math.cos(f - az) > .8) && k < 5;
					m.leaf(path[1 + k], az, (hide ? .75 : .3) + r() * .35, .26 + r() * .06, {
						stalk: .075,
						droop: 1.1,
						fold: .2,
						wave: .06,
						tint: .84 + r() * .32,
						n: 8
					});
				}
			}
			for (let k = 0; k < 5; k++) m.leaf([
				0,
				.2 + k * .05,
				0
			], k * GOLD + 1, .4, .22, {
				stalk: .09,
				droop: 1,
				tint: .86 + r() * .2,
				n: 8
			});
			fruit.forEach(([a, h], j) => {
				const p0 = [
					Math.sin(a) * .11,
					h - .05,
					Math.cos(a) * .11
				];
				m.hang(p0, .4, () => {
					const e = polar(a, 0), p = add([
						0,
						h - .1,
						0
					], e, .23), c = [
						[
							.24,
							.47,
							.12
						],
						[
							.74,
							.09,
							.05
						],
						[
							.22,
							.45,
							.12
						],
						[
							.66,
							.24,
							.07
						]
					][j];
					m.tube(curve(p0, add(p, [
						0,
						.075,
						0
					]), add(p, [
						0,
						-.012,
						0
					]), 7), [.009, .0125], GREEN);
					m.round(p, .185, (v, z) => .077 * Math.sin(Math.PI * (.09 + v * .84)) ** .38 * (1 - .08 * v) * (1 + (.045 + .075 * v) * Math.cos(z * 4)), (v, z) => mix(c, [
						.33,
						.5,
						.15
					], j === 3 ? .5 + .5 * Math.sin(z * TAU + v * 3) : 0), {
						axis: [
							0,
							-1,
							0
						],
						S: 40,
						R: 24,
						lift: dimple(.05, .25, .1)
					});
					m.round(add(p, [
						0,
						-.013,
						0
					]), .017, (v) => .03 * Math.sin(Math.PI * v) ** .5, () => GREEN, {
						S: 12,
						R: 5
					});
				});
			});
		}
	},
	Grape: {
		tilt: .26,
		look: .74,
		size: .88,
		span: 1.25,
		leaf: {
			out: [
				[
					0,
					0,
					1
				],
				[.045, -.13],
				[.1, -.31],
				[.24, -.42],
				[.42, -.38],
				[.55, -.2],
				[.62, -.02],
				[.72, .14],
				[
					.76,
					.36,
					1
				],
				[.63, .47],
				[.5, .55],
				[.41, .69],
				[.22, .9],
				[
					0,
					1.08,
					1
				]
			],
			teeth: 13,
			bite: .07,
			from: .13,
			veins: 6,
			rise: 0,
			rays: [
				[0, .97],
				[1.1, .82],
				[2.2, .5]
			],
			hue: HUE.soft
		},
		grow: (m, r) => {
			const at = .5;
			branch(m, r, 13, .33, [at], {
				stalk: .17,
				droop: .75,
				fold: .1,
				wave: .06,
				n: 9,
				m: 8
			});
			drop(m, at, .12, .02, (b) => {
				for (let k = 0; k < 92; k++) {
					const v = k / 92, a = k * GOLD, w = (.012 + .152 * (1 - v) ** .62 * Math.min(1, .5 + v * 4)) * (k % 5 ? 1 : .55), s = .0325 + r() * .005, c = mix([
						.2,
						.075,
						.23
					], [
						.37,
						.14,
						.33
					], r());
					m.round([
						b[0] + Math.sin(a) * w,
						b[1] - .03 - v * .45,
						b[2] + Math.cos(a) * w
					], s * 2, ball(s), (q) => mix(c, [
						.47,
						.39,
						.56
					], .16 + q * .22), {
						S: 14,
						R: 9
					});
				}
			}, .009);
			for (const [t, d] of [[.88, 1], [.22, -1]]) {
				const p = limb(t);
				m.part = {
					at: p,
					far: .4,
					way: [
						0,
						0,
						1
					],
					beat: t * 9
				};
				m.tube(Array.from({ length: 40 }, (_, i) => {
					const q = i / 39, a = q * 17;
					return [
						p[0] + d * q * .12 + Math.cos(a) * .03 * q,
						p[1] - q * .26,
						p[2] + .08 * q + Math.sin(a) * .03 * q
					];
				}), [.0048, .002], [
					.45,
					.57,
					.25
				], STEMMY, 6);
				m.part = null;
			}
		}
	},
	Orange: {
		tilt: .3,
		look: .8,
		size: .99,
		span: 1.25,
		leaf: {
			out: [
				[0, 0],
				[.1, .05],
				[.21, .2],
				[.25, .42],
				[.215, .64],
				[.12, .84],
				[.045, .95],
				[
					0,
					1,
					1
				]
			],
			veins: 11,
			rise: .11,
			hue: HUE.deep
		},
		grow: (m, r) => {
			const f = [
				.36,
				.62,
				.86
			];
			branch(m, r, 30, .31, f, {
				stalk: .05,
				droop: .75,
				fold: .24,
				wave: .04
			});
			f.forEach((t, j) => drop(m, t, [
				.17,
				.2,
				.13
			][j], [
				0,
				.03,
				.1
			][j], (b) => {
				const s = .137 - j * .006;
				m.round(add(b, [
					0,
					-s * 1.93,
					0
				]), s * 1.95, ball(s), (v) => mix([
					.9,
					.42,
					.035
				], [
					.91,
					.5,
					.06
				], v), {
					S: 40,
					R: 26,
					kind: PEEL,
					lift: dimple(.035, .08)
				});
				sepals(m, add(b, [
					0,
					-.004,
					0
				]), 5, .024, .02, -.05);
			}));
		}
	},
	Apple: {
		tilt: .3,
		look: .8,
		size: .99,
		span: 1.25,
		leaf: {
			out: [
				[0, 0],
				[.12, .035],
				[.255, .18],
				[.305, .38],
				[.28, .58],
				[.18, .78],
				[.07, .92],
				[
					0,
					1,
					1
				]
			],
			teeth: 27,
			bite: .02,
			veins: 8,
			rise: .15,
			hue: HUE.blue
		},
		grow: (m, r) => {
			const f = [.4, .72];
			branch(m, r, 27, .29, f, {
				stalk: .085,
				droop: .85,
				fold: .2,
				wave: .05
			});
			f.forEach((t, j) => drop(m, t, [.17, .19][j], [0, .08][j], (b) => {
				const s = .15 - j * .008;
				m.round(add(b, [
					0,
					-s * 1.62,
					0
				]), s * 1.98, (v, z) => ball(s * 1)(v) * (.86 + .22 * v) * (1 + .018 * Math.cos(z * 5) * (1 - v)), (v, z) => mix([
					.62,
					.055,
					.05
				], [
					.8,
					.6,
					.2
				], Math.min(.85, Math.max(0, .42 * Math.sin(z * TAU + 2.4) + .1 * Math.sin(z * 150) + Math.max(0, v - .8) * 2.2 + Math.max(0, .1 - v) * 3))), {
					S: 72,
					R: 30,
					lift: dimple(.19, .16, .09)
				});
			}));
		}
	},
	Squash: {
		look: .26,
		tilt: .4,
		size: .86,
		span: 1.4,
		leaf: {
			out: [
				[
					0,
					0,
					1
				],
				[.035, -.13],
				[.14, -.33],
				[.32, -.41],
				[.5, -.33],
				[.55, -.2],
				[
					.43,
					-.08,
					1
				],
				[.6, -.03],
				[.8, .08],
				[.86, .27],
				[.76, .42],
				[.56, .42],
				[
					.37,
					.34,
					1
				],
				[.43, .55],
				[.4, .79],
				[.21, .94],
				[
					0,
					1.03,
					1
				]
			],
			teeth: 19,
			bite: .04,
			from: .08,
			veins: 6,
			rise: 0,
			rays: [
				[0, .97],
				[1.27, .84],
				[2.32, .55]
			],
			hue: HUE.blue
		},
		grow: (m, r) => {
			soil(m, r, .66);
			for (let k = 0; k < 13; k++) {
				const a = k * GOLD + .5, low = k / 13, front = Math.cos(a - .75) > .75 || Math.cos(a + .75) > .8;
				m.leaf([
					Math.sin(a) * .05,
					-.01,
					Math.cos(a) * .05
				], a, 1.3 - low * .55 + (front ? .12 : 0), .37 + r() * .06, {
					stalk: front ? .34 : .5 - low * .16 + r() * .08,
					droop: 1.15,
					fold: .1,
					wave: .07,
					tint: .84 + r() * .3,
					n: 10,
					m: 10
				});
			}
			m.sway = () => 0;
			m.round([
				.38,
				-.125,
				.4
			], .235, (v, z) => .172 * Math.sin(Math.PI * (.05 + v * .9)) ** .55 * (1 - .075 * Math.abs(Math.cos(z * 5)) ** 5), (_v, z) => mix([
				.86,
				.43,
				.07
			], [
				.7,
				.35,
				.06
			], .7 * Math.abs(Math.cos(z * TAU * 5)) ** 8), {
				S: 90,
				R: 26,
				lift: dimple(.16, .3, .05)
			});
			m.tube(curve([
				.38,
				.075,
				.4
			], [
				.385,
				.13,
				.4
			], [
				.33,
				.165,
				.41
			], 6), (v) => .025 - v * .008, [
				.42,
				.5,
				.24
			], STEMMY, 7);
			m.sway = (p) => p[1] * .4;
			for (const [a, d, h, s] of [[
				-.72,
				.47,
				.2,
				1
			], [
				-1.5,
				.4,
				.26,
				.8
			]]) {
				const p = [
					Math.sin(a) * d,
					h,
					Math.cos(a) * d
				], up = unit([
					Math.sin(a) * .55,
					1,
					Math.cos(a) * .55
				]), e = unit(cross(up, [
					0,
					0,
					1
				])), g = cross(e, up);
				m.part = {
					at: [
						0,
						0,
						0
					],
					far: .8,
					way: [
						0,
						1,
						0
					],
					beat: a
				};
				m.tube(curve([
					0,
					0,
					0
				], [
					p[0] * .6,
					h * .9,
					p[2] * .6
				], p, 7), [.011, .0095], GREEN);
				m.kind = PETAL;
				m.grid(Array.from({ length: 11 }, (_, i) => Array.from({ length: 41 }, (_, j) => {
					const v = i / 10, z = -(j % 40) / 40 * TAU, lobe = Math.abs(Math.cos(z * 2.5)) ** .8, k = s * (.014 + .1 * v ** 1.7 * (.72 + .36 * lobe)), y = s * (.15 * v ** .8 * (.8 + .22 * lobe) - Math.max(0, v - .75) * .1);
					return add(add(add(p, up, y), e, Math.cos(z) * k), g, Math.sin(z) * k);
				})), false, (i) => mix([
					.8,
					.5,
					.05
				], [
					.96,
					.7,
					.07
				], i / 10));
				m.round(add(p, up, .02), .075 * s, (v) => .013 * Math.sin(Math.PI * (.2 + v * .7)), () => [
					.93,
					.58,
					.06
				], {
					axis: up,
					S: 10,
					R: 6,
					kind: SOFT
				});
				for (let q = 0; q < 5; q++) m.petal(p, q / 5 * TAU, .8, .05, .009, GREEN, { droop: -.3 });
				m.part = null;
			}
		}
	},
	Strawberry: {
		look: .2,
		tilt: .5,
		size: 1.22,
		span: 1.3,
		one: (m) => {
			m.sway = () => 0;
			m.pinnate([
				0,
				0,
				0
			], 0, Math.PI / 2 - .1, .56, [[
				.96,
				.92,
				1.5
			]], 1, {
				droop: .25,
				wave: .015,
				n: 18,
				m: 12
			});
		},
		leaf: {
			out: [
				[0, 0],
				[.05, .05],
				[.2, .22],
				[.355, .46],
				[.4, .66],
				[.34, .84],
				[.18, .96],
				[0, 1]
			],
			teeth: 10,
			bite: .055,
			from: .2,
			blunt: true,
			veins: 9,
			rise: .17,
			hue: HUE.mid
		},
		grow: (m, r) => {
			soil(m, r, .5);
			for (let k = 0; k < 18; k++) {
				const a = k * GOLD, low = k / 18, front = Math.cos(a - .1) > .5;
				m.pinnate([
					Math.sin(a) * .03,
					-.01,
					Math.cos(a) * .03
				], a, 1.3 - low * .85 + (front ? .3 : 0), .035, [[
					1,
					4.9,
					1.4
				]], 5.4, {
					stalk: .2 + r() * .1 + (1 - low) * .07,
					droop: 1,
					fold: .08,
					tint: .85 + r() * .3,
					n: 8,
					m: 6
				});
			}
			m.sway = () => 0;
			for (const [a, d, y] of [
				[
					.42,
					.4,
					.075
				],
				[
					-.3,
					.36,
					.1
				],
				[
					1.2,
					.41,
					.07
				],
				[
					-1.15,
					.4,
					.08
				]
			]) {
				const p = [
					Math.sin(a) * d,
					y,
					Math.cos(a) * d
				], ax = unit([
					Math.sin(a) * .25,
					-1,
					Math.cos(a) * .25
				]), s = .052, green = a < -1, f = (v) => s * Math.sin(Math.PI * Math.min(1, .2 + v * .79)) ** .72 * (1 - .12 * v);
				m.part = {
					at: [
						0,
						.1,
						0
					],
					far: 1.4,
					way: [
						0,
						1,
						0
					],
					beat: a
				};
				m.tube(curve([
					0,
					0,
					0
				], [
					p[0] * .62,
					.33,
					p[2] * .62
				], p, 10), [.0055, .0042], [
					.5,
					.55,
					.28
				]);
				m.round(p, .115, f, () => green ? [
					.72,
					.74,
					.42
				] : [
					.7,
					.045,
					.04
				], {
					axis: ax,
					S: 26,
					R: 18
				});
				const e = unit(cross(ax, [
					0,
					0,
					1
				])), g = cross(e, ax);
				for (let q = 0; q < 62; q++) {
					const v = .08 + q / 62 * .84, z = q * GOLD, w = (1 - Math.cos(Math.PI * v)) / 2, out = add(add([
						0,
						0,
						0
					], e, Math.cos(z)), g, Math.sin(z));
					m.round(add(add(p, ax, v * .115 - .004), out, f(v) - .0012), .008, (u) => .0024 * Math.sin(Math.PI * u), () => [
						.86,
						.66,
						.26
					], {
						axis: ax,
						S: 5,
						R: 3,
						kind: SOFT
					});
					void w;
				}
				for (let q = 0; q < 9; q++) m.petal(p, q / 9 * TAU, .05, .046, .02, GREEN, {
					droop: .7,
					tip: .6
				});
				m.part = null;
			}
			m.sway = (p) => Math.max(0, p[1]);
			for (const [a, h, d] of [
				[
					.95,
					.37,
					.24
				],
				[
					-.75,
					.4,
					.2
				],
				[
					3.6,
					.42,
					.16
				]
			]) {
				const p = [
					Math.sin(a) * d,
					h,
					Math.cos(a) * d
				], u = polar(a, .95);
				m.part = {
					at: [
						0,
						0,
						0
					],
					far: .9,
					way: polar(a, 0),
					beat: a
				};
				m.tube(curve([
					0,
					0,
					0
				], [
					p[0] * .3,
					h * .6,
					p[2] * .3
				], p, 8), [.005, .004], [
					.46,
					.57,
					.27
				]);
				const e = unit(cross(u, [
					0,
					1,
					0
				])), g = cross(e, u);
				for (let q = 0; q < 5; q++) {
					const z = q / 5 * TAU, o = unit(add(add(add([
						0,
						0,
						0
					], e, Math.cos(z)), g, Math.sin(z)), u, .25));
					m.kind = PETAL;
					m.sheet(p, o, unit(cross(o, u)), .052, (v) => Math.max(5e-4, .025 * Math.sin(Math.PI * Math.min(1, .1 + v * .86)) ** .5), 0, false, [
						.95,
						.95,
						.92
					], {
						n: 5,
						m: 4,
						droop: -.3,
						wave: .02
					});
				}
				m.round(p, .018, (v) => .0145 * Math.sqrt(1 - v * v), () => [
					.88,
					.68,
					.14
				], {
					axis: u,
					S: 12,
					R: 6,
					kind: SOFT
				});
				m.part = null;
			}
		}
	},
	Peach: {
		tilt: .3,
		look: .8,
		size: .93,
		span: 1.25,
		leaf: {
			out: [
				[0, 0],
				[.035, .04],
				[.09, .18],
				[.128, .38],
				[.125, .56],
				[.085, .78],
				[.03, .93],
				[
					0,
					1,
					1
				]
			],
			teeth: 34,
			bite: .009,
			veins: 13,
			rise: .08,
			rib: .009,
			hue: HUE.mid
		},
		grow: (m, r) => {
			const f = [.4, .72];
			branch(m, r, 32, .43, f, {
				stalk: .035,
				droop: 1.15,
				fold: .3,
				wave: .12,
				n: 12
			});
			f.forEach((t, j) => drop(m, t, [.1, .12][j], [0, .06][j], (b) => {
				const s = .143 - j * .007;
				m.round(add(b, [
					0,
					-s * 1.86,
					0
				]), s * 1.96, (v, z) => ball(s)(v) * (1 - .075 * Math.max(0, Math.cos(z - 1.15)) ** 40 * (.4 + v)) * (1 + .05 * Math.max(0, .12 - v)), (v, z) => mix([
					.93,
					.63,
					.31
				], [
					.74,
					.2,
					.15
				], Math.min(1, Math.max(0, .36 + .5 * Math.sin(z * TAU + 2.2) + .07 * Math.sin(z * 90 + v * 20) - Math.max(0, .15 - v) * 2))), {
					S: 72,
					R: 28,
					kind: SOFT,
					lift: dimple(.13, .14)
				});
			}, .009));
		}
	},
	"Cherry_(including_sour)": {
		tilt: .3,
		look: .8,
		size: .99,
		span: 1.25,
		leaf: {
			out: [
				[0, 0],
				[.07, .04],
				[.185, .2],
				[.245, .42],
				[.24, .6],
				[.15, .79],
				[.045, .93],
				[
					0,
					1,
					1
				]
			],
			teeth: 24,
			bite: .026,
			veins: 9,
			rise: .14,
			hue: HUE.deep
		},
		grow: (m, r) => {
			const f = [
				.33,
				.56,
				.82
			];
			branch(m, r, 27, .31, f, {
				stalk: .085,
				droop: .95,
				fold: .2,
				wave: .05
			});
			f.forEach((t, j) => {
				const n = j === 1 ? 2 : 3;
				for (let k = 0; k < n; k++) drop(m, t, .22 + r() * .07, (k - (n - 1) / 2) * .115, (b) => m.round(add(b, [
					0,
					-.112,
					k % 2 * .05
				]), .122, (v, z) => ball(.0635)(v) * (1 - .03 * Math.max(0, Math.cos(z)) ** 12), () => [
					.47,
					.018,
					.045
				], {
					S: 26,
					R: 18,
					lift: dimple(.13, .16)
				}), .0042);
			});
		}
	}
};
export const CROPS_3D = Object.keys(KINDS);
export const file = (crop) => crop.replace(/[^A-Za-z]/g, "");
/** Leaves deep inside a plant get less light: count what stands between each point and the open sky. */
function shade(m) {
	const N = 26, v = m.v, box = new Float32Array(N ** 3), cell = (p, o) => Math.floor((p + o) / 2.6 * N), at = (x, y, z) => {
		const a = cell(x, 1.3), b = cell(y, .5), c = cell(z, 1.3);
		return a < 0 || b < 0 || c < 0 || a >= N || b >= N || c >= N ? -1 : (a * N + b) * N + c;
	};
	for (let i = 0; i < v.length; i += FLOATS) {
		const k = at(v[i], v[i + 1], v[i + 2]);
		if (k >= 0 && v[i + 11] !== SHADOW) box[k] = Math.min(1, box[k] + (v[i + 11] === LEAFY ? .05 : .02));
	}
	for (let i = 0; i < v.length; i += FLOATS) {
		if (v[i + 11] === SHADOW) continue;
		let s = 0;
		for (const [x, y, z] of [
			[
				0,
				1,
				0
			],
			[
				.6,
				.75,
				.3
			],
			[
				-.6,
				.75,
				.3
			],
			[
				0,
				.7,
				-.7
			],
			[
				.3,
				.4,
				.85
			],
			[
				-.4,
				.3,
				.85
			]
		]) for (const d of [
			.13,
			.24,
			.38
		]) {
			const k = at(v[i] + x * d, v[i + 1] + y * d, v[i + 2] + z * d);
			if (k >= 0) s += box[k];
		}
		const f = .62 + .38 * Math.exp(-s * .2);
		v[i + 8] *= f;
		v[i + 9] *= f;
		v[i + 10] *= f;
	}
}
/* ---------- drawing ---------- */
const MOVE = `attribute vec3 p;attribute vec2 u;attribute vec3 k,d;uniform float t,w;
vec3 blown(){float g=w*(.75+.25*sin(t*.37)),h=k.z;return p+vec3(sin(t*.8)+.35*sin(t*1.9+1.),0.,.55*cos(t*.63))*k.y*k.y*.05*g+d*(sin(t*(1.05+.5*fract(h*3.17))+h*6.28)+.3*sin(t*2.6+h*11.))*.075*g;}`;
const VS = `${MOVE}attribute vec3 n,c;uniform mat4 m,lm;uniform mat3 r;varying vec3 N,C,P,O,S;varying vec2 U;varying float K;
void main(){vec3 q=blown();P=r*q;N=r*n;C=c;U=u;K=k.x;O=p;vec4 s=lm*vec4(q,1.);S=s.xyz*.5+.5;gl_Position=m*vec4(q,1.);}`;
const VD = `${MOVE}uniform mat4 lm;varying vec2 U;varying float K;void main(){U=u;K=k.x;gl_Position=k.x>8.5?vec4(2.,2.,2.,1.):lm*vec4(blown(),1.);}`;
const HEAD = `#ifdef GL_FRAGMENT_PRECISION_HIGH
precision highp float;
#else
precision mediump float;
#endif
uniform sampler2D s;varying vec2 U;varying float K;
bool is(float a){return abs(K-a)<.5;}`;
const FD = `${HEAD}void main(){if(is(1.)&&texture2D(s,U).a<.5)discard;vec4 e=fract(gl_FragCoord.z*vec4(1.,255.,65025.,16581375.));gl_FragColor=e-e.yzww*vec4(1./255.,1./255.,1./255.,0.);}`;
const FS = (bump, taps) => `${bump ? "#extension GL_OES_standard_derivatives:enable\n" : ""}${HEAD}varying vec3 N,C,P,O,S;uniform sampler2D z;uniform float px,on;
float hash(vec3 q){q=fract(q*.3183+.1);q*=17.;return fract(q.x*q.y*q.z*(q.x+q.y+q.z));}
float noise(vec3 x){vec3 i=floor(x),f=fract(x);f=f*f*(3.-2.*f);return mix(mix(mix(hash(i),hash(i+vec3(1,0,0)),f.x),mix(hash(i+vec3(0,1,0)),hash(i+vec3(1,1,0)),f.x),f.y),mix(mix(hash(i+vec3(0,0,1)),hash(i+vec3(1,0,1)),f.x),mix(hash(i+vec3(0,1,1)),hash(i+vec3(1,1,1)),f.x),f.y),f.z);}
float lit(float bias){if(on<.01)return 1.;float a=0.;for(int i=0;i<${taps};i++)for(int j=0;j<${taps};j++){vec2 o=(vec2(float(i),float(j))-${((taps - 1) / 2).toFixed(1)})*px*1.35;a+=step(S.z-bias,dot(texture2D(z,S.xy+o),vec4(1.,1./255.,1./65025.,1./16581375.)));}return mix(1.,a/${(taps * taps).toFixed(1)},on);}
float lum(vec2 u){vec4 x=texture2D(s,u);return dot(x.rgb,vec3(.4,.5,.1))/max(x.a,.05);}
float grain(vec3 q){return is(7.)?noise(q*105.)*.5+noise(q*30.)*.35:is(3.)?noise(q*34.)+noise(q*90.)*.55:is(5.)?noise(q*vec3(34.,90.,34.)):is(4.)?noise(q*60.)*.55+noise(q*130.)*.3:noise(q*22.)*.25;}
void main(){
vec3 l=normalize(vec3(-.42,.78,.52)),v=normalize(vec3(-P.xy*.18,1.));
if(is(9.)){float d=length(O.xz),a=(1.-lit(.004))*.34+.26*exp(-d*d*5.);a*=1.-smoothstep(.75,1.45,d);if(!gl_FrontFacing)a=0.;gl_FragColor=vec4(vec3(.02,.05,.03)*a,a);return;}
vec3 b=C;float a=1.;bool leaf=is(1.);
if(leaf){vec4 x=texture2D(s,U);${bump ? "a=clamp((x.a-.5)/max(fwidth(x.a),.001)+.5,0.,1.);" : "a=smoothstep(.35,.65,x.a);"}if(a<.04)discard;b*=x.rgb/max(x.a,.05);}
bool thin=leaf||is(6.);vec3 n=normalize(N);bool back=!gl_FrontFacing;if(back)n=-n;
if(leaf)b=mix(b,b*vec3(1.12,1.05,.72),noise(O*7.)*.55);else if(!is(6.))b*=.82+.36*noise(O*(is(3.)?26.:is(2.)?6.:13.));
if(back&&leaf)b=mix(b,vec3(.55,.66,.44),.42);
${bump ? `vec3 dx=dFdx(P),dy=dFdy(P);float h,hx,hy,g;if(leaf){h=lum(U);hx=lum(U+dFdx(U));hy=lum(U+dFdy(U));g=back?-.022:.017;}else{vec3 ox=dFdx(O),oy=dFdy(O);h=grain(O);hx=grain(O+ox);hy=grain(O+oy);g=is(3.)?.026:is(7.)?.0042:is(5.)?.012:is(4.)?.006:is(2.)?.0006:.003;}
vec3 r1=cross(dy,n),r2=cross(n,dx);float e=dot(dx,r1);if(!is(6.))n=normalize(abs(e)*n-sign(e)*g*((hx-h)*r1+(hy-h)*r2));` : ""}
b=b*b;float d=dot(n,l),k=lit(thin?.012:.006),wrap=is(4.)?.35:.1;
vec3 sky=vec3(.70,.80,.84),low=vec3(.36,.35,.26),amb=mix(low,sky,n.y*.5+.5)*.84+vec3(.10,.11,.10)*max(0.,dot(n,normalize(vec3(.8,.1,.6))));
vec3 o=b*(amb+vec3(1.62,1.50,1.26)*max(0.,(d+wrap)/(1.+wrap))*k);
if(thin)o+=b*vec3(1.15,1.25,.35)*max(0.,-d)*k*1.05;
vec3 h2=normalize(l+v);float shine=leaf?(back?.05:.17):is(2.)?.55:is(7.)?.2:is(4.)||is(3.)?0.:.07,tight=leaf?22.:is(2.)?90.:is(7.)?24.:18.,f=pow(1.-max(0.,dot(n,v)),4.);
o+=vec3(1.,.97,.9)*shine*pow(max(0.,dot(n,h2)),tight)*(.25+.75*k);
if(is(2.)){vec3 q=reflect(-v,n);o+=vec3(.95,1.,1.)*(.05*smoothstep(.45,1.,dot(q,normalize(vec3(.8,.3,.45))))+.04*smoothstep(0.,1.,q.y));}
o+=sky*f*(is(4.)?.22:is(2.)?.2:leaf?.05:.03);
o=o*(1.+o*.12)/(1.+o*.42);gl_FragColor=vec4(sqrt(o)*1.06*a,a);}`;
export function grow(crop, leaf, still, c) {
	const k = KINDS[crop] ?? KINDS.Cotton, r = seeded(7 + crop.length * 31), m = new Mesh(k.leaf), slim = m.box.x * 2 / (m.box.hi - m.box.lo) < .6;
	c.width = leaf && !k.leaf.blades ? slim || !still ? 1024 : 2048 : k.leaf.blades ? 256 : slim ? 512 : 1024;
	c.height = leaf ? 2048 : 1024;
	paint(c.getContext("2d"), c.width, c.height, k.leaf, m.line, m.box, r);
	if (leaf) {
		m.sway = () => 0;
		if (k.one) k.one(m);
		else m.leaf([
			0,
			0,
			0
		], 0, Math.PI / 2 - .1, 1, {
			stalk: .2,
			droop: .3,
			fold: .12,
			wave: .012,
			n: 26,
			m: 18
		});
	} else {
		k.grow(m, r);
		shade(m);
		if (k.span !== 1.25) ground(m);
	}
	let lo = 9, hi = -9, wideX = 0;
	for (let i = 0; i < m.v.length; i += FLOATS) {
		lo = Math.min(lo, m.v[i + 1]);
		hi = Math.max(hi, m.v[i + 1]);
		wideX = Math.max(wideX, Math.abs(m.v[i]));
	}
	const look = leaf ? (lo + hi) / 2 : k.look ?? .6, tilt = leaf ? 0 : k.tilt ?? .24, size = leaf ? 1.72 / Math.max(hi - lo, wideX * 2) : k.size ?? 1, span = leaf ? Math.max(hi - lo, wideX * 2) * .62 : k.span ?? 1.3;
	// Where the named parts of the leaf are, found on the leaf itself.
	const R = m.leafRows, b = m.box, on = (x, y) => {
		const i = Math.min(R.length - 1.001, Math.max(0, (y - b.lo) / (b.hi - b.lo) * (R.length - 1))), j = Math.min(R[0].length - 1.001, Math.max(0, (x / b.x + 1) / 2 * (R[0].length - 1))), a = Math.floor(i), e = Math.floor(j);
		return mix(mix(R[a][e], R[a][e + 1], j - e), mix(R[a + 1][e], R[a + 1][e + 1], j - e), i - a);
	}, ew = wide(m.line, .42);
	const spots = leaf ? {
		tip: on(0, .985),
		edge: on(ew * .97, .42),
		midrib: on(0, k.leaf.blades ? .3 : .55),
		vein: on(-ew * (k.leaf.blades ? .6 : .5), k.leaf.blades ? .55 : .5),
		stalk: k.leaf.blades ? [
			-.6,
			.8,
			0
		] : k.one ? [
			0,
			.06,
			0
		] : [
			0,
			.1,
			-.01
		]
	} : {};
	return {
		V: new Float32Array(m.v),
		I: new Uint32Array(m.i),
		pic: c,
		mid: [
			0,
			look,
			0
		],
		spots,
		single: leaf,
		look,
		tilt,
		size,
		span
	};
}
const NAMES = [
	["p", 3],
	["n", 3],
	["u", 2],
	["c", 3],
	["k", 3],
	["d", 3]
];
const context = (canvas, still) => canvas.getContext("webgl", {
	alpha: true,
	antialias: true,
	premultipliedAlpha: true,
	preserveDrawingBuffer: still,
	powerPreference: "low-power",
	failIfMajorPerformanceCaveat: !still
});
const compile = (g, a, b) => {
	const P = g.createProgram();
	for (const [t, s] of [[g.VERTEX_SHADER, a], [g.FRAGMENT_SHADER, b]]) {
		const x = g.createShader(t);
		g.shaderSource(x, s);
		g.compileShader(x);
		g.attachShader(P, x);
	}
	NAMES.forEach(([n], i) => g.bindAttribLocation(P, i, n));
	g.linkProgram(P);
	return P;
};
const programs = (g, still) => {
	const bump = !!g.getExtension("OES_standard_derivatives");
	return [compile(g, VS, FS(bump, still ? 7 : 3)), compile(g, VD, FD)];
};
const made = new WeakMap();
/** Lets the graphics driver get ready in the background. Asking it for the answer too early would hold the whole screen still, for seconds on a slow phone. */
export async function prepare(canvas) {
	const g = context(canvas, false), x = g?.getExtension("KHR_parallel_shader_compile");
	if (!g || !x) return;
	const both = programs(g, false);
	made.set(canvas, both);
	for (let i = 0; i < 400 && !g.isContextLost() && !both.every((P) => g.getProgramParameter(P, x.COMPLETION_STATUS_KHR)); i++) await new Promise((ok) => setTimeout(ok, 30));
}
/** Null when the phone has no usable WebGL: the caller keeps its still picture. `still` draws a large picture once, at the best quality. */
export function plant3d(canvas, still = false) {
	const g = context(canvas, still);
	if (!g) return null;
	if (!g.getExtension("OES_element_index_uint")) return null;
	const ask = (P) => {
		if (!g.getProgramParameter(P, g.LINK_STATUS)) {
			if (still) console.error(g.getAttachedShaders(P).map((x) => g.getShaderInfoLog(x)).join());
			return null;
		}
		const u = {};
		for (const n of [
			"m",
			"lm",
			"r",
			"t",
			"w",
			"s",
			"z",
			"px",
			"on"
		]) u[n] = g.getUniformLocation(P, n);
		return {
			P,
			u
		};
	};
	const both = made.get(canvas) ?? programs(g, still), A = ask(both[0]), B = ask(both[1]);
	if (!A || !B) return null;
	const MAP = still ? 2048 : 1024, vb = g.createBuffer(), ib = g.createBuffer(), tx = g.createTexture(), dt = g.createTexture(), fb = g.createFramebuffer(), rb = g.createRenderbuffer();
	const flat = (f) => {
		g.texParameteri(g.TEXTURE_2D, g.TEXTURE_MIN_FILTER, f);
		g.texParameteri(g.TEXTURE_2D, g.TEXTURE_WRAP_S, g.CLAMP_TO_EDGE);
		g.texParameteri(g.TEXTURE_2D, g.TEXTURE_WRAP_T, g.CLAMP_TO_EDGE);
	};
	g.activeTexture(g.TEXTURE1);
	g.bindTexture(g.TEXTURE_2D, dt);
	g.texImage2D(g.TEXTURE_2D, 0, g.RGBA, MAP, MAP, 0, g.RGBA, g.UNSIGNED_BYTE, null);
	flat(g.NEAREST);
	g.texParameteri(g.TEXTURE_2D, g.TEXTURE_MAG_FILTER, g.NEAREST);
	g.bindFramebuffer(g.FRAMEBUFFER, fb);
	g.framebufferTexture2D(g.FRAMEBUFFER, g.COLOR_ATTACHMENT0, g.TEXTURE_2D, dt, 0);
	g.bindRenderbuffer(g.RENDERBUFFER, rb);
	g.renderbufferStorage(g.RENDERBUFFER, g.DEPTH_COMPONENT16, MAP, MAP);
	g.framebufferRenderbuffer(g.FRAMEBUFFER, g.DEPTH_ATTACHMENT, g.RENDERBUFFER, rb);
	const cast = g.checkFramebufferStatus(g.FRAMEBUFFER) === g.FRAMEBUFFER_COMPLETE;
	g.bindFramebuffer(g.FRAMEBUFFER, null);
	g.activeTexture(g.TEXTURE0);
	g.enable(g.DEPTH_TEST);
	g.blendFunc(g.ONE, g.ONE_MINUS_SRC_ALPHA);
	g.bindBuffer(g.ARRAY_BUFFER, vb);
	g.bindBuffer(g.ELEMENT_ARRAY_BUFFER, ib);
	let at = 0;
	NAMES.forEach(([, s], i) => {
		g.enableVertexAttribArray(i);
		g.vertexAttribPointer(i, s, g.FLOAT, false, FLOATS * 4, at);
		at += s * 4;
	});
	let count = 0, look = .6, tilt = .12, size = 1, span = 1.3, single = false, M = [];
	const me = {
		view: {
			yaw: 0,
			pitch: 0,
			zoom: 1
		},
		triangles: 0,
		bytes: 0,
		level: 2,
		spots: {},
		mid: [
			0,
			.6,
			0
		],
		show(crop, leaf = false) {
			const c = document.createElement("canvas");
			me.put(grow(crop, leaf, still, c));
			c.width = 1;
		},
		put(d) {
			({single, look, tilt, size, span} = d);
			me.mid = d.mid;
			me.spots = d.spots;
			me.view.at = undefined;
			g.bindTexture(g.TEXTURE_2D, tx);
			g.pixelStorei(g.UNPACK_PREMULTIPLY_ALPHA_WEBGL, true);
			g.texImage2D(g.TEXTURE_2D, 0, g.RGBA, g.RGBA, g.UNSIGNED_BYTE, d.pic);
			g.generateMipmap(g.TEXTURE_2D);
			flat(g.LINEAR_MIPMAP_LINEAR);
			const an = g.getExtension("EXT_texture_filter_anisotropic");
			if (an) g.texParameterf(g.TEXTURE_2D, an.TEXTURE_MAX_ANISOTROPY_EXT, 4);
			g.bufferData(g.ARRAY_BUFFER, d.V, g.STATIC_DRAW);
			g.bufferData(g.ELEMENT_ARRAY_BUFFER, d.I, g.STATIC_DRAW);
			count = d.I.length;
			me.triangles = count / 3;
			me.bytes = d.V.byteLength + d.I.byteLength + d.pic.width * d.pic.height * 16 / 3 + MAP * MAP * 6;
		},
		size() {
			const d = Math.min(me.level === 2 ? 2 : 1.25, devicePixelRatio || 1), w = Math.round(canvas.clientWidth * d), h = Math.round(canvas.clientHeight * d);
			if (w && h && (canvas.width !== w || canvas.height !== h)) {
				canvas.width = w;
				canvas.height = h;
			}
		},
		draw(t, wind = 1) {
			const W = canvas.width, H = canvas.height, { yaw, zoom, at: mid = me.mid } = me.view, pitch = me.view.pitch + tilt, cy = Math.cos(yaw), sy = Math.sin(yaw), cp = Math.cos(pitch), sp = Math.sin(pitch);
			// rows of the turn: first about the stem, then towards the viewer
			const R = [
				cy,
				0,
				sy,
				sy * sp,
				cp,
				-cy * sp,
				-sy * cp,
				sp,
				cy * cp
			], f = 4.35 * size * zoom * Math.min(1, W / H * 1.12), D = 4.6;
			const row = (i, v) => [
				R[i * 3],
				R[i * 3 + 1],
				R[i * 3 + 2],
				v - R[i * 3] * mid[0] - R[i * 3 + 1] * mid[1] - R[i * 3 + 2] * mid[2]
			], X = row(0, 0), Y = row(1, 0), Z = row(2, -D), a = W / H, n = 1, z = 12;
			M = [
				0,
				1,
				2,
				3
			].flatMap((c) => [
				X[c] * f / a,
				Y[c] * f,
				Z[c] * -(z + n) / (z - n) + (c === 3 ? -2 * z * n / (z - n) : 0),
				-Z[c]
			]);
			// The lamp stays with the viewer, so the plant turns under it as on a turntable.
			const l = unit([
				-.42,
				.78,
				.52
			]), s = unit(cross([
				0,
				1,
				0
			], l)), q = cross(l, s), turn = (e) => [
				e[0] * R[0] + e[1] * R[3] + e[2] * R[6],
				e[0] * R[1] + e[1] * R[4] + e[2] * R[7],
				e[0] * R[2] + e[1] * R[5] + e[2] * R[8]
			], c = [
				0,
				look,
				0
			], ax = [
				turn(s),
				turn(q),
				turn(l)
			], k = 1 / span;
			const LM = [
				0,
				1,
				2,
				3
			].flatMap((i) => i < 3 ? [
				ax[0][i] * k,
				ax[1][i] * k,
				-ax[2][i] * k * .5,
				0
			] : [
				-dot(ax[0], c) * k,
				-dot(ax[1], c) * k,
				dot(ax[2], c) * k * .5,
				1
			]), shadows = cast && me.level > 0;
			for (const [p, target] of [[B, fb], [A, null]]) {
				if (target && !shadows) continue;
				g.useProgram(p.P);
				g.bindFramebuffer(g.FRAMEBUFFER, target);
				g.viewport(0, 0, target ? MAP : W, target ? MAP : H);
				const e = target ? 1 : 0;
				g.clearColor(e, e, e, e);
				g.clear(g.COLOR_BUFFER_BIT | g.DEPTH_BUFFER_BIT);
				if (target) g.disable(g.BLEND);
				else g.enable(g.BLEND);
				g.uniformMatrix4fv(p.u.lm, false, LM);
				g.uniform1f(p.u.t, t);
				g.uniform1f(p.u.w, wind);
				g.uniform1i(p.u.s, 0);
				if (!target) {
					g.uniformMatrix4fv(p.u.m, false, M);
					g.uniformMatrix3fv(p.u.r, false, [
						R[0],
						R[3],
						R[6],
						R[1],
						R[4],
						R[7],
						R[2],
						R[5],
						R[8]
					]);
					g.uniform1i(p.u.z, 1);
					g.uniform1f(p.u.px, 1 / MAP);
					g.uniform1f(p.u.on, shadows ? single ? .3 : 1 : 0);
				}
				g.drawElements(g.TRIANGLES, count, g.UNSIGNED_INT, 0);
			}
		},
		place(p) {
			const [x, y, , w] = [
				0,
				1,
				2,
				3
			].map((i) => M[i] * p[0] + M[4 + i] * p[1] + M[8 + i] * p[2] + M[12 + i]);
			return [(x / w + 1) / 2, (1 - y / w) / 2];
		},
		end() {
			g.getExtension("WEBGL_lose_context")?.loseContext();
		}
	};
	return me;
}
/** Watches how fast frames come and makes the drawing lighter on a slow phone. False: too slow even so. */
export function pace(p) {
	let last = 0, sum = 0, n = 0;
	return (t) => {
		const d = t - last;
		last = t;
		if (d > 400) return true;
		sum += d;
		if (++n < 20) return true;
		const slow = sum / n;
		sum = n = 0;
		if (slow > 55) {
			if (!p.level) return false;
			p.level = p.level - 1;
			p.size();
		}
		return true;
	};
}
/** A breeze that rises, falls and ends by itself. Waits while `busy` says the phone has more important work. */
export function breeze(p, seconds, o = {}) {
	let raf = 0, s = 0, last = 0, fine = pace(p), begun = false;
	const step = (t) => {
		const d = t - last;
		if (d >= 30) {
			last = t;
			const ok = fine(t);
			if (o.busy?.() && s) s = Math.max(s, seconds - .3);
			s += Math.min(.1, d / 1e3);
			p.draw(s, Math.sin(Math.PI * Math.min(1, s / seconds)) ** .6);
			if (!begun) {
				begun = true;
				o.first?.();
			}
			if (!ok) s = seconds;
		}
		if (s < seconds && !document.hidden) raf = requestAnimationFrame(step);
		else o.done?.();
	};
	raf = requestAnimationFrame((t) => {
		last = t - 40;
		step(t);
	});
	return () => cancelAnimationFrame(raf);
}
