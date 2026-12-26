def norm_angle(a):
    return math.atan2(math.sin(a), math.cos(a))


def tool_origin_from_center(cx, cy, yaw):
    c = math.cos(yaw)
    s = math.sin(yaw)
    lcx = 0.1204545455
    lcy = 0.0170454545
    return cx - (c * lcx - s * lcy), cy - (s * lcx + c * lcy)


def tool_center_from_origin(tx, ty, yaw):
    c = math.cos(yaw)
    s = math.sin(yaw)
    lcx = 0.1204545455
    lcy = 0.0170454545
    return tx + c * lcx - s * lcy, ty + s * lcx + c * lcy


def make_l_model(nx_s, ny_s, nx_h, ny_h, inset=0.002):
    xs = np.linspace(inset, 0.15 - inset, nx_s)
    ys = np.linspace(-0.025 + inset, 0.025 - inset, ny_s)
    gx, gy = np.meshgrid(xs, ys)
    shaft = np.column_stack((gx.ravel(), gy.ravel()))
    xh = np.linspace(0.15 + inset, 0.20 - inset, nx_h)
    yh = np.linspace(-0.025 + inset, 0.10 - inset, ny_h)
    hx, hy = np.meshgrid(xh, yh)
    head = np.column_stack((hx.ravel(), hy.ravel()))
    return np.vstack((shaft, head))


def voxel_downsample_2d(xy, cell):
    if len(xy) == 0:
        return xy
    min_x = float(np.min(xy[:, 0]))
    min_y = float(np.min(xy[:, 1]))
    ix = np.floor((xy[:, 0] - min_x) / cell).astype(np.int64)
    iy = np.floor((xy[:, 1] - min_y) / cell).astype(np.int64)
    stride = int(np.max(iy)) + 10
    keys = ix * stride + iy
    uniq, inv, cnt = np.unique(keys, return_inverse=True, return_counts=True)
    sx = np.bincount(inv, weights=xy[:, 0]) / cnt
    sy = np.bincount(inv, weights=xy[:, 1]) / cnt
    return np.column_stack((sx, sy))


def largest_cluster_3d(pts, radius=0.06, dz_max=0.08, cell=0.015):
    if len(pts) <= 20:
        return pts
    min_x = float(np.min(pts[:, 0]))
    min_y = float(np.min(pts[:, 1]))
    ix = np.floor((pts[:, 0] - min_x) / cell).astype(np.int64)
    iy = np.floor((pts[:, 1] - min_y) / cell).astype(np.int64)
    stride = int(np.max(iy)) + 10
    keys = ix * stride + iy
    uniq, inv, cnt = np.unique(keys, return_inverse=True, return_counts=True)
    n_cells = len(uniq)
    if n_cells <= 1:
        return pts
    if n_cells > 400:
        cell2 = cell * 2.0
        ix = np.floor((pts[:, 0] - min_x) / cell2).astype(np.int64)
        iy = np.floor((pts[:, 1] - min_y) / cell2).astype(np.int64)
        stride = int(np.max(iy)) + 10
        keys = ix * stride + iy
        uniq, inv, cnt = np.unique(keys, return_inverse=True, return_counts=True)
        n_cells = len(uniq)
        if n_cells <= 1 or n_cells > 400:
            med_xyz = np.median(pts, axis=0)
            r_xy = np.linalg.norm(pts[:, :2] - med_xyz[:2], axis=1)
            r_z = np.abs(pts[:, 2] - med_xyz[2])
            sub = pts[(r_xy < 0.35) & (r_z < 0.12)]
            return sub if len(sub) >= 8 else pts
    cx = np.bincount(inv, weights=pts[:, 0]) / cnt
    cy = np.bincount(inv, weights=pts[:, 1]) / cnt
    cz = np.bincount(inv, weights=pts[:, 2]) / cnt
    dx = cx[:, np.newaxis] - cx[np.newaxis, :]
    dy = cy[:, np.newaxis] - cy[np.newaxis, :]
    dz = np.abs(cz[:, np.newaxis] - cz[np.newaxis, :])
    adj = ((dx * dx + dy * dy) <= (radius * radius)) & (dz <= dz_max)
    visited = [False] * n_cells
    best_comp = []
    best_weight = -1
    for i in range(n_cells):
        if visited[i]:
            continue
        stack = [i]
        visited[i] = True
        comp = []
        weight = 0
        while stack:
            cur = stack.pop()
            comp.append(cur)
            weight += int(cnt[cur])
            nbrs = np.where(adj[cur])[0]
            for nb in nbrs:
                ni = int(nb)
                if not visited[ni]:
                    visited[ni] = True
                    stack.append(ni)
        if weight > best_weight:
            best_weight = weight
            best_comp = comp
    keep_cell = np.zeros(n_cells, dtype=bool)
    keep_cell[np.array(best_comp, dtype=np.int64)] = True
    kept = pts[keep_cell[inv]]
    if len(kept) >= 8:
        return kept
    return pts


def remove_isolated_2d(xy, radius, min_neighbors):
    if len(xy) <= min_neighbors + 1:
        return xy
    r2 = radius * radius
    dx = xy[:, 0:1] - xy[:, 0][np.newaxis, :]
    dy = xy[:, 1:2] - xy[:, 1][np.newaxis, :]
    d2 = dx * dx + dy * dy
    nbrs = np.sum(d2 <= r2, axis=1) - 1
    keep = xy[nbrs >= min_neighbors]
    if len(keep) >= 8:
        return keep
    return xy


def xy_bbox_diag(xy):
    if len(xy) < 2:
        return 0.0
    span_x = float(np.percentile(xy[:, 0], 98) - np.percentile(xy[:, 0], 2))
    span_y = float(np.percentile(xy[:, 1], 98) - np.percentile(xy[:, 1], 2))
    return math.hypot(span_x, span_y)


def find_top_plane_z(z, bin_width=0.002):
    if len(z) == 0:
        return 0.05
    z_lo = float(np.percentile(z, 2))
    z_hi = float(np.percentile(z, 98))
    if z_hi - z_lo < 0.006 or len(z) < 20:
        return float(np.median(z))
    n_bins = max(5, min(60, int(math.ceil((z_hi - z_lo) / bin_width))))
    hist, edges = np.histogram(z, bins=n_bins, range=(z_lo, z_hi))
    centers = 0.5 * (edges[:-1] + edges[1:])
    if len(hist) >= 3:
        sm = 0.5 * hist.astype(float)
        sm[1:] += 0.25 * hist[:-1]
        sm[:-1] += 0.25 * hist[1:]
    else:
        sm = hist.astype(float)
    max_cnt = float(np.max(sm))
    top_limit = z_hi - max(0.025, 0.55 * (z_hi - z_lo))
    chosen = None
    for frac in (0.25, 0.14):
        thresh = max(3.0, frac * max_cnt)
        for i in range(len(sm) - 1, -1, -1):
            if centers[i] < top_limit:
                break
            if sm[i] >= thresh:
                left_ok = (i == 0) or (sm[i] >= sm[i - 1])
                right_ok = (i == len(sm) - 1) or (sm[i] >= sm[i + 1])
                if left_ok and right_ok:
                    chosen = float(centers[i])
                    break
        if chosen is not None:
            break
    if chosen is None:
        peak_i = int(np.argmax(sm))
        chosen = float(centers[peak_i])
    in_peak = z[np.abs(z - chosen) <= 0.005]
    if len(in_peak) >= 5:
        return float(np.median(in_peak))
    return chosen


def extract_tool_points(pts):
    z = pts[:, 2]
    med_z = float(np.median(z))
    pts = pts[np.abs(z - med_z) < 0.09]
    if len(pts) < 10:
        return None, 0.025

    z = pts[:, 2]
    z_top = find_top_plane_z(z, bin_width=0.002)
    tool_z = z_top - 0.025

    top_pts = pts[np.abs(z - z_top) <= 0.008]
    body_pts = pts[(z >= z_top - 0.042) & (z <= z_top + 0.008)]
    if len(body_pts) < 15:
        body_pts = pts[(z >= tool_z - 0.030) & (z <= z_top + 0.010)]

    if len(top_pts) >= 35 and xy_bbox_diag(top_pts[:, :2]) >= 0.16:
        if len(body_pts) >= 20:
            top_vox = len(voxel_downsample_2d(top_pts[:, :2], 0.010))
            body_vox = len(voxel_downsample_2d(body_pts[:, :2], 0.010))
            if top_vox >= 0.65 * body_vox:
                return top_pts, tool_z
            return body_pts, tool_z
        return top_pts, tool_z
    if len(body_pts) >= 15:
        return body_pts, tool_z
    return pts, tool_z


def build_jfa_dist_grid(xy, res=0.002, pad=0.055):
    min_x = float(np.min(xy[:, 0])) - pad
    max_x = float(np.max(xy[:, 0])) + pad
    min_y = float(np.min(xy[:, 1])) - pad
    max_y = float(np.max(xy[:, 1])) + pad
    span = max(max_x - min_x, max_y - min_y)
    if span / res > 210.0:
        res = span / 210.0
    w = max(4, int(math.ceil((max_x - min_x) / res)) + 1)
    h = max(4, int(math.ceil((max_y - min_y) / res)) + 1)
    gx = min_x + np.arange(w, dtype=np.float64)[np.newaxis, :] * res
    gy = min_y + np.arange(h, dtype=np.float64)[:, np.newaxis] * res
    sx = np.full((h, w), 1e6, dtype=np.float64)
    sy = np.full((h, w), 1e6, dtype=np.float64)
    ic = np.clip(np.rint((xy[:, 0] - min_x) / res).astype(np.int64), 0, w - 1)
    ir = np.clip(np.rint((xy[:, 1] - min_y) / res).astype(np.int64), 0, h - 1)
    sx[ir, ic] = xy[:, 0]
    sy[ir, ic] = xy[:, 1]
    best_d2 = (gx - sx) * (gx - sx) + (gy - sy) * (gy - sy)

    step = 1
    limit = max(h, w)
    while step < limit:
        step *= 2
    steps = []
    while step >= 1:
        steps.append(step)
        step //= 2
    steps.append(1)

    offsets = [
        (-1, -1), (-1, 0), (-1, 1),
        (0, -1),           (0, 1),
        (1, -1),  (1, 0),  (1, 1),
    ]

    for s in steps:
        prev_sx = sx.copy()
        prev_sy = sy.copy()
        for orr, occ in offsets:
            dr = orr * s
            dc = occ * s
            if abs(dr) >= h or abs(dc) >= w:
                continue
            if dr >= 0:
                r_dst = slice(0, h - dr)
                r_src = slice(dr, h)
            else:
                r_dst = slice(-dr, h)
                r_src = slice(0, h + dr)
            if dc >= 0:
                c_dst = slice(0, w - dc)
                c_src = slice(dc, w)
            else:
                c_dst = slice(-dc, w)
                c_src = slice(0, w + dc)
            csx = prev_sx[r_src, c_src]
            csy = prev_sy[r_src, c_src]
            ddx = gx[:, c_dst] - csx
            ddy = gy[r_dst, :] - csy
            cand_d2 = ddx * ddx + ddy * ddy
            cur_d2 = best_d2[r_dst, c_dst]
            better = cand_d2 < cur_d2
            if np.any(better):
                cur_d2[better] = cand_d2[better]
                sx_dst = sx[r_dst, c_dst]
                sy_dst = sy[r_dst, c_dst]
                sx_dst[better] = csx[better]
                sy_dst[better] = csy[better]

    dist_grid = np.sqrt(np.maximum(best_d2, 0.0))
    return dist_grid, min_x, min_y, res


def query_dist_grid(wx, wy, dist_grid, x0, y0, res, cap):
    h, w = dist_grid.shape
    fx = (wx - x0) / res
    fy = (wy - y0) / res
    inside = (fx >= 0.0) & (fx <= float(w - 1)) & (fy >= 0.0) & (fy <= float(h - 1))
    ix = np.clip(np.floor(fx).astype(np.int64), 0, w - 2)
    iy = np.clip(np.floor(fy).astype(np.int64), 0, h - 2)
    ax = np.clip(fx - ix, 0.0, 1.0)
    ay = np.clip(fy - iy, 0.0, 1.0)
    d00 = dist_grid[iy, ix]
    d01 = dist_grid[iy, ix + 1]
    d10 = dist_grid[iy + 1, ix]
    d11 = dist_grid[iy + 1, ix + 1]
    d = (1.0 - ay) * ((1.0 - ax) * d00 + ax * d01) + ay * ((1.0 - ax) * d10 + ax * d11)
    return np.where(inside, np.minimum(d, cap), cap)


def dist_to_l_sq(px, py):
    d1x = np.maximum(np.maximum(0.0 - px, px - 0.20), 0.0)
    d1y = np.maximum(np.maximum(-0.025 - py, py - 0.025), 0.0)
    d1sq = d1x * d1x + d1y * d1y
    d2x = np.maximum(np.maximum(0.15 - px, px - 0.20), 0.0)
    d2y = np.maximum(np.maximum(0.0 - py, py - 0.10), 0.0)
    d2sq = d2x * d2x + d2y * d2y
    return np.minimum(d1sq, d2sq)


def score_l_pose_grid(tx, ty, yaw, xy_ds, model_xy, dist_grid, x0, y0, res, delta, cap, w_out=1.2):
    if len(xy_ds) == 0:
        return 1e9
    c = math.cos(yaw)
    s = math.sin(yaw)
    dx = xy_ds[:, 0] - tx
    dy = xy_ds[:, 1] - ty
    lx = c * dx + s * dy
    ly = -s * dx + c * dy
    cap_sq = cap * cap
    d_out_sq = np.minimum(dist_to_l_sq(lx, ly), cap_sq)
    mx = tx + c * model_xy[:, 0] - s * model_xy[:, 1]
    my = ty + s * model_xy[:, 0] + c * model_xy[:, 1]
    d_m = query_dist_grid(mx, my, dist_grid, x0, y0, res, cap)
    d_m2p_sq = d_m * d_m
    if delta > 0.0:
        d_o = np.sqrt(d_out_sq + 1e-12)
        e_out = np.where(d_o <= delta, d_out_sq, 2.0 * delta * d_o - delta * delta)
        e_m2p = np.where(d_m <= delta, d_m2p_sq, 2.0 * delta * d_m - delta * delta)
        return float(w_out * np.mean(e_out) + np.mean(e_m2p))
    return float(w_out * np.mean(d_out_sq) + np.mean(d_m2p_sq))


def score_l_pose_exact(tx, ty, yaw, xy_ds, model_xy, delta, cap, w_out=1.25):
    if len(xy_ds) == 0:
        return 1e9
    c = math.cos(yaw)
    s = math.sin(yaw)
    dx = xy_ds[:, 0] - tx
    dy = xy_ds[:, 1] - ty
    lx = c * dx + s * dy
    ly = -s * dx + c * dy
    cap_sq = cap * cap
    d_out_sq = np.minimum(dist_to_l_sq(lx, ly), cap_sq)
    diff_x = model_xy[:, 0:1] - lx[np.newaxis, :]
    diff_y = model_xy[:, 1:2] - ly[np.newaxis, :]
    d_m2p_sq = np.minimum(np.min(diff_x * diff_x + diff_y * diff_y, axis=1), cap_sq)
    if delta > 0.0:
        d_o = np.sqrt(d_out_sq + 1e-12)
        d_m = np.sqrt(d_m2p_sq + 1e-12)
        e_out = np.where(d_o <= delta, d_out_sq, 2.0 * delta * d_o - delta * delta)
        e_m2p = np.where(d_m <= delta, d_m2p_sq, 2.0 * delta * d_m - delta * delta)
        return float(w_out * np.mean(e_out) + np.mean(e_m2p))
    return float(w_out * np.mean(d_out_sq) + np.mean(d_m2p_sq))


def pose_rmse(tx, ty, yaw, xy_ds, model_xy):
    if len(xy_ds) == 0:
        return 1e9
    c = math.cos(yaw)
    s = math.sin(yaw)
    dx = xy_ds[:, 0] - tx
    dy = xy_ds[:, 1] - ty
    lx = c * dx + s * dy
    ly = -s * dx + c * dy
    d_out_sq = dist_to_l_sq(lx, ly)
    diff_x = model_xy[:, 0:1] - lx[np.newaxis, :]
    diff_y = model_xy[:, 1:2] - ly[np.newaxis, :]
    d_m2p_sq = np.min(diff_x * diff_x + diff_y * diff_y, axis=1)
    return float(math.sqrt(0.5 * (float(np.mean(d_out_sq)) + float(np.mean(d_m2p_sq)))))


def refine_moves(full_grid):
    if full_grid:
        moves = []
        for dx in (-1.0, 0.0, 1.0):
            for dy in (-1.0, 0.0, 1.0):
                for dyaw in (-1.0, 0.0, 1.0):
                    if dx != 0.0 or dy != 0.0 or dyaw != 0.0:
                        moves.append((dx, dy, dyaw))
        return moves
    return [
        (1.0, 0.0, 0.0), (-1.0, 0.0, 0.0),
        (0.0, 1.0, 0.0), (0.0, -1.0, 0.0),
        (0.0, 0.0, 1.0), (0.0, 0.0, -1.0),
        (1.0, 1.0, 0.0), (1.0, -1.0, 0.0),
        (-1.0, 1.0, 0.0), (-1.0, -1.0, 0.0),
        (1.0, 0.0, 1.0), (-1.0, 0.0, -1.0),
        (0.0, 1.0, 1.0), (0.0, -1.0, -1.0),
    ]


def local_shift_snap(tx, ty, yaw, xy_ds, model_xy, grid_info, delta, cap):
    dist_grid, x0, y0, res = grid_info
    cx0, cy0 = tool_center_from_origin(tx, ty, yaw)
    best_sc = score_l_pose_grid(tx, ty, yaw, xy_ds, model_xy, dist_grid, x0, y0, res, delta, cap)
    best_tx = tx
    best_ty = ty
    for sx_off in (-0.024, -0.012, 0.0, 0.012, 0.024):
        for sy_off in (-0.024, -0.012, 0.0, 0.012, 0.024):
            if sx_off == 0.0 and sy_off == 0.0:
                continue
            ntx, nty = tool_origin_from_center(cx0 + sx_off, cy0 + sy_off, yaw)
            sc = score_l_pose_grid(ntx, nty, yaw, xy_ds, model_xy, dist_grid, x0, y0, res, delta, cap)
            if sc < best_sc:
                best_sc = sc
                best_tx = ntx
                best_ty = nty
    return best_sc, best_tx, best_ty, yaw


def refine_l_pose_grid(tx, ty, yaw, xy_ds, model_xy, grid_info, delta, cap, step_xy, step_yaw, n_rounds, max_tries, full_grid):
    dist_grid, x0, y0, res = grid_info
    best_cx, best_cy = tool_center_from_origin(tx, ty, yaw)
    best_yaw = yaw
    best_sc = score_l_pose_grid(tx, ty, yaw, xy_ds, model_xy, dist_grid, x0, y0, res, delta, cap)
    moves = refine_moves(full_grid)
    cur_sxy = step_xy
    cur_syaw = step_yaw
    for round_idx in range(n_rounds):
        improved = True
        tries = 0
        while improved and tries < max_tries:
            improved = False
            tries += 1
            base_cx = best_cx
            base_cy = best_cy
            base_yaw = best_yaw
            for mx, my, ma in moves:
                ncx = base_cx + mx * cur_sxy
                ncy = base_cy + my * cur_sxy
                nyaw = base_yaw + ma * cur_syaw
                ntx, nty = tool_origin_from_center(ncx, ncy, nyaw)
                sc = score_l_pose_grid(ntx, nty, nyaw, xy_ds, model_xy, dist_grid, x0, y0, res, delta, cap)
                if sc < best_sc:
                    best_sc = sc
                    best_cx = ncx
                    best_cy = ncy
                    best_yaw = nyaw
                    improved = True
        cur_sxy *= 0.5
        cur_syaw *= 0.5
    best_tx, best_ty = tool_origin_from_center(best_cx, best_cy, best_yaw)
    return best_sc, best_tx, best_ty, norm_angle(best_yaw)


def refine_l_pose_exact(tx, ty, yaw, xy_ds, model_xy, delta, cap, step_xy, step_yaw, n_rounds, max_tries, full_grid):
    best_cx, best_cy = tool_center_from_origin(tx, ty, yaw)
    best_yaw = yaw
    best_sc = score_l_pose_exact(tx, ty, yaw, xy_ds, model_xy, delta, cap)
    moves = refine_moves(full_grid)
    cur_sxy = step_xy
    cur_syaw = step_yaw
    for round_idx in range(n_rounds):
        improved = True
        tries = 0
        while improved and tries < max_tries:
            improved = False
            tries += 1
            base_cx = best_cx
            base_cy = best_cy
            base_yaw = best_yaw
            for mx, my, ma in moves:
                ncx = base_cx + mx * cur_sxy
                ncy = base_cy + my * cur_sxy
                nyaw = base_yaw + ma * cur_syaw
                ntx, nty = tool_origin_from_center(ncx, ncy, nyaw)
                sc = score_l_pose_exact(ntx, nty, nyaw, xy_ds, model_xy, delta, cap)
                if sc < best_sc:
                    best_sc = sc
                    best_cx = ncx
                    best_cy = ncy
                    best_yaw = nyaw
                    improved = True
        cur_sxy *= 0.5
        cur_syaw *= 0.5
    best_tx, best_ty = tool_origin_from_center(best_cx, best_cy, best_yaw)
    return best_sc, best_tx, best_ty, norm_angle(best_yaw)


def pca_yaw_seeds(xy):
    if len(xy) < 6:
        return []
    centered = xy - np.mean(xy, axis=0)
    cov = np.cov(centered.T)
    if cov.shape != (2, 2):
        return []
    vals, vecs = np.linalg.eigh(cov)
    major = vecs[:, int(np.argmax(vals))]
    base = math.atan2(float(major[1]), float(major[0]))
    out = []
    for off in (-0.42, -0.22, 0.0, 0.22, 0.42):
        out.append(norm_angle(base + off))
        out.append(norm_angle(base + math.pi + off))
    return out


def search_yaw_list(yaw_list, xy_coarse, xy_fine, xy_exact, model_coarse, model_med, model_fine, grid_info):
    dist_grid, x0, y0, res = grid_info
    cx_med = float(np.median(xy_coarse[:, 0]))
    cy_med = float(np.median(xy_coarse[:, 1]))
    cx_avg = float(np.mean(xy_coarse[:, 0]))
    cy_avg = float(np.mean(xy_coarse[:, 1]))

    candidates = []
    for yw_val in yaw_list:
        yw = float(yw_val)
        c = math.cos(yw)
        s = math.sin(yw)
        rx = c * xy_coarse[:, 0] + s * xy_coarse[:, 1]
        ry = -s * xy_coarse[:, 0] + c * xy_coarse[:, 1]
        x_lo = float(np.percentile(rx, 2))
        x_hi = float(np.percentile(rx, 98))
        y_lo = float(np.percentile(ry, 2))
        y_hi = float(np.percentile(ry, 98))
        x_p5 = float(np.percentile(rx, 5))
        x_p95 = float(np.percentile(rx, 95))
        y_p5 = float(np.percentile(ry, 5))
        y_p95 = float(np.percentile(ry, 95))
        x_min = float(np.min(rx))
        x_max = float(np.max(rx))
        y_min = float(np.min(ry))
        y_max = float(np.max(ry))
        loc_candidates = [
            (0.5 * (x_lo + x_hi) - 0.10, 0.5 * (y_lo + y_hi) - 0.0375),
            (0.5 * (x_p5 + x_p95) - 0.10, 0.5 * (y_p5 + y_p95) - 0.0375),
            (0.5 * (x_min + x_max) - 0.10, 0.5 * (y_min + y_max) - 0.0375),
            (c * cx_avg + s * cy_avg - 0.1204545, -s * cx_avg + c * cy_avg - 0.0170455),
            (c * cx_med + s * cy_med - 0.1204545, -s * cx_med + c * cy_med - 0.0170455),
            (x_hi - 0.20, y_hi - 0.10),
            (x_lo, y_lo + 0.025),
            (x_hi - 0.20, y_lo + 0.025),
            (x_lo, y_hi - 0.10),
            (x_p5, y_p5 + 0.025),
            (x_p95 - 0.20, y_p95 - 0.10),
            (x_p95 - 0.20, y_p5 + 0.025),
            (x_max - 0.20, y_min + 0.025),
        ]
        best_for_yaw = None
        for lx0, ly0 in loc_candidates:
            tx = c * lx0 - s * ly0
            ty = s * lx0 + c * ly0
            sc = score_l_pose_grid(tx, ty, yw, xy_coarse, model_coarse, dist_grid, x0, y0, res, 0.015, 0.045)
            if best_for_yaw is None or sc < best_for_yaw[0]:
                best_for_yaw = (sc, tx, ty, yw)
        if best_for_yaw is not None:
            candidates.append(best_for_yaw)

    if len(candidates) == 0:
        return None
    candidates.sort(key=lambda item: item[0])

    seeds = []
    seed_centers = []
    for item in candidates:
        sc, tx, ty, yw = item
        ccx, ccy = tool_center_from_origin(tx, ty, yw)
        far = True
        for idx in range(len(seeds)):
            prev = seeds[idx]
            pcx, pcy = seed_centers[idx]
            dyaw = abs(norm_angle(yw - prev[3]))
            dc = math.hypot(ccx - pcx, ccy - pcy)
            if dyaw < 0.12 and dc < 0.020:
                far = False
                break
        if far:
            seeds.append(item)
            seed_centers.append((ccx, ccy))
            if len(seeds) >= 14:
                break

    med_refined = []
    for idx in range(len(seeds)):
        sc0, tx0, ty0, yw0 = seeds[idx]
        if idx < 8:
            sc0, tx0, ty0, yw0 = local_shift_snap(tx0, ty0, yw0, xy_coarse, model_coarse, grid_info, 0.014, 0.040)
        r = refine_l_pose_grid(tx0, ty0, yw0, xy_fine, model_med, grid_info, 0.010, 0.032, 0.009, 0.048, 5, 4, False)
        med_refined.append(r)
    med_refined.sort(key=lambda item: item[0])

    fine_refined = []
    for sc1, tx1, ty1, yw1 in med_refined[:5]:
        r1 = refine_l_pose_grid(tx1, ty1, yw1, xy_fine, model_fine, grid_info, 0.006, 0.022, 0.004, 0.024, 5, 4, True)
        fine_refined.append(r1)
    fine_refined.sort(key=lambda item: item[0])

    best_final = None
    for sc2, tx2, ty2, yw2 in fine_refined[:3]:
        r2 = refine_l_pose_exact(tx2, ty2, yw2, xy_exact, model_fine, 0.0045, 0.016, 0.002, 0.012, 5, 4, True)
        if best_final is None or r2[0] < best_final[0]:
            best_final = r2

    return best_final


def fit_tool_pose(pts, seed_yaw=None):
    finite = np.all(np.isfinite(pts), axis=1)
    pts = pts[finite]
    if len(pts) < 10:
        return None
    pts = largest_cluster_3d(pts, radius=0.06, dz_max=0.08, cell=0.015)
    if len(pts) < 10:
        return None

    use_pts, tool_z = extract_tool_points(pts)
    if use_pts is None or len(use_pts) < 10:
        return None

    med2 = np.median(use_pts[:, :2], axis=0)
    r2 = np.linalg.norm(use_pts[:, :2] - med2, axis=1)
    use_pts = use_pts[r2 < 0.28]
    if len(use_pts) < 10:
        return None

    xy = use_pts[:, :2]
    if len(xy) > 250:
        xy_coarse = remove_isolated_2d(voxel_downsample_2d(xy, 0.010), 0.030, 2)
        xy_fine = remove_isolated_2d(voxel_downsample_2d(xy, 0.005), 0.022, 2)
    elif len(xy) >= 80:
        xy_coarse = remove_isolated_2d(voxel_downsample_2d(xy, 0.008), 0.030, 2)
        xy_fine = remove_isolated_2d(voxel_downsample_2d(xy, 0.004), 0.022, 2)
    else:
        xy_coarse = remove_isolated_2d(xy, 0.030, 2)
        xy_fine = xy_coarse

    if len(xy_coarse) < 6 or len(xy_fine) < 8:
        return None

    xy_exact = xy_fine
    if len(xy_exact) > 260:
        xy_exact = voxel_downsample_2d(xy_exact, 0.007)
        if len(xy_exact) > 260:
            xy_exact = voxel_downsample_2d(xy_exact, 0.009)

    grid_info = build_jfa_dist_grid(xy_fine, res=0.002, pad=0.055)
    model_coarse = make_l_model(12, 4, 4, 10, inset=0.003)
    model_med = make_l_model(17, 5, 5, 14, inset=0.0025)
    model_fine = make_l_model(21, 7, 7, 18, inset=0.002)

    max_prior = math.radians(75.0)
    primary_yaws = list(np.linspace(-max_prior, max_prior, 101))
    pca_seeds = pca_yaw_seeds(xy_coarse)
    for pyw in pca_seeds:
        if abs(pyw) <= max_prior:
            primary_yaws.append(pyw)
    if seed_yaw is not None:
        sy = norm_angle(seed_yaw)
        for off in (-0.45, -0.22, 0.0, 0.22, 0.45):
            cand = norm_angle(sy + off)
            if abs(cand) <= max_prior:
                primary_yaws.append(cand)

    best_primary = search_yaw_list(primary_yaws, xy_coarse, xy_fine, xy_exact, model_coarse, model_med, model_fine, grid_info)
    best_final = best_primary

    need_fallback = best_primary is None
    if best_primary is not None:
        rmse = pose_rmse(best_primary[1], best_primary[2], best_primary[3], xy_exact, model_fine)
        if rmse > 0.011:
            need_fallback = True

    if need_fallback:
        full_yaws = list(np.linspace(-math.pi, math.pi, 181)[:-1]) + pca_seeds
        if seed_yaw is not None:
            for off in (-0.45, -0.22, 0.0, 0.22, 0.45):
                full_yaws.append(norm_angle(seed_yaw + off))
                full_yaws.append(norm_angle(seed_yaw + math.pi + off))
        best_full = search_yaw_list(full_yaws, xy_coarse, xy_fine, xy_exact, model_coarse, model_med, model_fine, grid_info)
        if best_final is None or (best_full is not None and best_full[0] < best_final[0]):
            best_final = best_full

    if best_final is None:
        return None
    return np.array([best_final[1], best_final[2], tool_z], dtype=float), norm_angle(best_final[3])


def estimate_cube_xyz(robot):
    cube_res = robot.find_color('blue')
    cube_xyz = np.array(cube_res[0], dtype=float) if cube_res is not None else None
    cube_yaw = float(cube_res[1]) if cube_res is not None else 0.0

    bpts = robot.color_points('blue')
    if bpts is not None:
        bp = np.asarray(bpts, dtype=float)
        if bp.ndim == 2 and bp.shape[1] >= 3 and len(bp) >= 8:
            fin = np.all(np.isfinite(bp[:, :3]), axis=1)
            bp = bp[fin, :3]
            if len(bp) >= 8:
                bp = largest_cluster_3d(bp, radius=0.04, dz_max=0.06, cell=0.010)
                med_xy = np.median(bp[:, :2], axis=0)
                med_z = float(np.median(bp[:, 2]))
                bp = bp[(np.linalg.norm(bp[:, :2] - med_xy, axis=1) < 0.06) & (np.abs(bp[:, 2] - med_z) < 0.06)]
                if len(bp) >= 8:
                    z_top = find_top_plane_z(bp[:, 2], bin_width=0.002)
                    top = bp[np.abs(bp[:, 2] - z_top) <= 0.004]
                    if len(top) < 6:
                        top = bp[np.abs(bp[:, 2] - z_top) <= 0.007]
                    if len(top) < 6:
                        top = bp[bp[:, 2] >= z_top - 0.012]
                    if len(top) >= 6:
                        span_x = float(np.percentile(top[:, 0], 98) - np.percentile(top[:, 0], 2))
                        span_y = float(np.percentile(top[:, 1], 98) - np.percentile(top[:, 1], 2))
                        if span_x >= 0.018 and span_y >= 0.018:
                            top_ds = voxel_downsample_2d(top[:, :2], 0.003)
                            c_xy = np.mean(top_ds, axis=0)
                            c_z = float(z_top) - 0.02
                            cube_xyz = np.array([float(c_xy[0]), float(c_xy[1]), c_z], dtype=float)
                    if cube_xyz is None:
                        cube_xyz = np.median(bp, axis=0).astype(float)
    return cube_xyz, cube_yaw


def perceive(robot, ctx):
    cube_xyz, cube_yaw = estimate_cube_xyz(robot)
    if cube_xyz is not None:
        ctx['cube_xyz'] = np.asarray(cube_xyz, dtype=float)
        ctx['cube_yaw'] = float(cube_yaw)
    else:
        ctx['cube_xyz'] = np.array([0.0, 0.0, 0.02], dtype=float)
        ctx['cube_yaw'] = 0.0

    red_res = robot.find_color('red')
    seed_yaw = norm_angle(float(red_res[1])) if red_res is not None else None

    tool_xyz = None
    tool_yaw = None
    raw_pts = robot.color_points('red')
    if raw_pts is not None:
        pts = np.asarray(raw_pts, dtype=float)
        if pts.ndim == 2 and pts.shape[1] >= 3 and len(pts) >= 10:
            fit = fit_tool_pose(pts[:, :3], seed_yaw=seed_yaw)
            if fit is not None:
                tool_xyz, tool_yaw = fit

    if tool_xyz is None and red_res is not None:
        r_xyz = np.array(red_res[0], dtype=float)
        r_yaw = norm_angle(float(red_res[1]))
        ox, oy = tool_origin_from_center(float(r_xyz[0]), float(r_xyz[1]), r_yaw)
        tool_xyz = np.array([ox, oy, 0.025], dtype=float)
        tool_yaw = r_yaw

    if tool_xyz is not None:
        ctx['tool_xyz'] = np.asarray(tool_xyz, dtype=float)
        ctx['tool_yaw'] = float(tool_yaw)
    else:
        ctx['tool_xyz'] = np.array([0.0, 0.0, 0.025], dtype=float)
        ctx['tool_yaw'] = 0.0
    ctx['base_xy'] = np.array([-0.615, 0.0], dtype=float)
    ctx['grasp_x_local'] = 0.04


def grasp_tool(robot, ctx):
    tool_xyz = ctx['tool_xyz']
    tool_yaw = float(ctx['tool_yaw'])
    gx_local = float(ctx.get('grasp_x_local', 0.04))
    c = math.cos(tool_yaw)
    s = math.sin(tool_yaw)
    gx = float(tool_xyz[0]) + c * gx_local
    gy = float(tool_xyz[1]) + s * gx_local
    z_grasp = float(tool_xyz[2]) + 0.002
    z_hover = z_grasp + 0.12

    robot.open()
    grip_offset = 0.0
    grip_yaw = tool_yaw
    if not robot.move([gx, gy, z_hover], grip_yaw):
        grip_offset = math.pi
        grip_yaw = norm_angle(tool_yaw + math.pi)
        robot.move([gx, gy, z_hover], grip_yaw)

    if not robot.move([gx, gy, z_grasp], grip_yaw):
        robot.move([gx, gy, z_grasp + 0.005], grip_yaw)
    robot.close()
    robot.move([gx, gy, z_hover], grip_yaw)

    ctx['z_grasp'] = z_grasp
    ctx['grip_yaw_offset'] = grip_offset
    ctx['grasp_x_local'] = gx_local


def execute_hook(robot, ctx):
    base_xy = np.asarray(ctx.get('base_xy', np.array([-0.615, 0.0])), dtype=float)
    cube_xy = np.asarray(ctx['cube_xyz'][:2], dtype=float)
    gx_local = float(ctx.get('grasp_x_local', 0.04))
    z_grasp = float(ctx.get('z_grasp', 0.027))
    grip_offset = float(ctx.get('grip_yaw_offset', 0.0))

    vec = cube_xy - base_xy
    phi_radial = math.atan2(float(vec[1]), float(vec[0]))
    z_hook = z_grasp + 0.008
    hover_levels = [z_grasp + 0.10, z_grasp + 0.075]
    delta_candidates = [0.08, 0.0, 0.16, 0.24, -0.08, 0.35, -0.15]
    pocket_candidates = [
        (0.112, 0.0625),
        (0.116, 0.0625),
        (0.120, 0.0625),
        (0.124, 0.0625),
        (0.112, 0.058),
    ]

    for lx_c, ly_c in pocket_candidates:
        rx_off = lx_c - gx_local
        ry_off = ly_c
        for delta in delta_candidates:
            phi = norm_angle(phi_radial + delta)
            yaw_cmd = norm_angle(phi + grip_offset)
            c = math.cos(phi)
            s = math.sin(phi)
            tcp_x = float(cube_xy[0]) - (c * rx_off - s * ry_off)
            tcp_y = float(cube_xy[1]) - (s * rx_off + c * ry_off)
            for z_hover in hover_levels:
                if robot.move([tcp_x, tcp_y, z_hover], yaw_cmd):
                    if robot.move([tcp_x, tcp_y, z_hook], yaw_cmd):
                        ctx['hook_tcp_xy'] = np.array([tcp_x, tcp_y], dtype=float)
                        ctx['hook_phi'] = phi
                        ctx['hook_yaw_cmd'] = yaw_cmd
                        ctx['hook_z'] = z_hook
                        ctx['hook_lx_c'] = lx_c
                        return True
    return False


def hook(robot, ctx):
    execute_hook(robot, ctx)


def execute_pull(robot, ctx):
    base_xy = np.asarray(ctx.get('base_xy', np.array([-0.615, 0.0])), dtype=float)
    cube_xy = np.asarray(ctx['cube_xyz'][:2], dtype=float)
    tcp_start = np.asarray(ctx['hook_tcp_xy'], dtype=float)
    phi = float(ctx['hook_phi'])
    yaw_cmd = float(ctx['hook_yaw_cmd'])
    z_hook = float(ctx['hook_z'])
    lx_c = float(ctx.get('hook_lx_c', 0.112))

    to_base = base_xy - cube_xy
    dist = float(np.linalg.norm(to_base))
    if dist < 1e-6:
        return
    u_radial = to_base / dist

    c = math.cos(phi)
    s = math.sin(phi)
    u_loc_y = -s * float(u_radial[0]) + c * float(u_radial[1])
    if u_loc_y >= 0.0:
        u_pull = u_radial
    else:
        u_pull = np.array([-c, -s], dtype=float)

    cos_rad = max(0.5, float(np.dot(u_pull, u_radial)))
    gap = max(0.0, (0.15 - lx_c) - 0.02)
    r_target = 0.44
    pull_dist = max(0.0, (dist - r_target) / cos_rad + gap)
    pull_dist = min(pull_dist, 0.55)

    n_steps = max(1, int(math.ceil(pull_dist / 0.04)))
    last_xy = tcp_start.copy()
    for step_idx in range(1, n_steps + 1):
        frac = float(step_idx) / n_steps
        p_xy = tcp_start + u_pull * (pull_dist * frac)
        if float(np.linalg.norm(p_xy - base_xy)) < 0.28:
            break
        if robot.move([float(p_xy[0]), float(p_xy[1]), z_hook], yaw_cmd):
            last_xy = p_xy
        else:
            break

    robot.move([float(last_xy[0]), float(last_xy[1]), z_hook + 0.09], yaw_cmd)


def pull(robot, ctx):
    if 'hook_tcp_xy' not in ctx:
        return
    execute_pull(robot, ctx)
    base_xy = np.asarray(ctx.get('base_xy', np.array([-0.615, 0.0])), dtype=float)
    new_cube, new_yaw = estimate_cube_xyz(robot)
    if new_cube is not None:
        if float(np.linalg.norm(new_cube[:2] - base_xy)) >= 0.56:
            ctx['cube_xyz'] = np.asarray(new_cube, dtype=float)
            ctx['cube_yaw'] = float(new_yaw)
            if execute_hook(robot, ctx):
                execute_pull(robot, ctx)