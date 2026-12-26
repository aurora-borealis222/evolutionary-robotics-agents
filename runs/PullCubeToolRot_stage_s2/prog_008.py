def norm_angle(a):
    return math.atan2(math.sin(a), math.cos(a))

def make_l_model(nx_s, ny_s, nx_h, ny_h):
    xs = np.linspace(0.004, 0.146, nx_s)
    ys = np.linspace(-0.021, 0.021, ny_s)
    gx, gy = np.meshgrid(xs, ys)
    shaft = np.column_stack((gx.ravel(), gy.ravel()))
    xh = np.linspace(0.154, 0.196, nx_h)
    yh = np.linspace(-0.021, 0.096, ny_h)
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

def dist_to_l_sq(px, py):
    d1x = np.maximum(np.maximum(0.0 - px, px - 0.2), 0.0)
    d1y = np.maximum(np.maximum(-0.025 - py, py - 0.025), 0.0)
    d1sq = d1x * d1x + d1y * d1y
    d2x = np.maximum(np.maximum(0.15 - px, px - 0.2), 0.0)
    d2y = np.maximum(np.maximum(0.0 - py, py - 0.1), 0.0)
    d2sq = d2x * d2x + d2y * d2y
    return np.minimum(d1sq, d2sq)

def score_l_pose(tx, ty, yaw, xy_ds, model_xy):
    c = math.cos(yaw)
    s = math.sin(yaw)
    dx = xy_ds[:, 0] - tx
    dy = xy_ds[:, 1] - ty
    lx = c * dx + s * dy
    ly = -s * dx + c * dy
    cap = 0.04 * 0.04
    d_out_sq = np.minimum(dist_to_l_sq(lx, ly), cap)
    diff_x = model_xy[:, 0:1] - lx[np.newaxis, :]
    diff_y = model_xy[:, 1:2] - ly[np.newaxis, :]
    d_m2p_sq = np.minimum(np.min(diff_x * diff_x + diff_y * diff_y, axis=1), cap)
    return float(np.mean(d_out_sq) + np.mean(d_m2p_sq))

def fit_tool_pose(pts):
    finite = np.all(np.isfinite(pts), axis=1)
    pts = pts[finite]
    if len(pts) < 10:
        return None
    med_xy = np.median(pts[:, :2], axis=0)
    r_xy = np.linalg.norm(pts[:, :2] - med_xy, axis=1)
    pts = pts[r_xy < 0.35]
    if len(pts) < 10:
        return None
    med_z = float(np.median(pts[:, 2]))
    pts = pts[np.abs(pts[:, 2] - med_z) < 0.05]
    if len(pts) < 10:
        return None
    z_top = float(np.percentile(pts[:, 2], 95))
    top_pts = pts[pts[:, 2] >= z_top - 0.015]
    if len(top_pts) >= 20:
        use_pts = top_pts
    else:
        use_pts = pts
    tool_z = float(np.median(use_pts[:, 2]) - 0.025)
    xy = use_pts[:, :2]
    xy_coarse = voxel_downsample_2d(xy, 0.008)
    xy_fine = voxel_downsample_2d(xy, 0.005)
    model_coarse = make_l_model(15, 5, 5, 12)
    model_fine = make_l_model(21, 7, 7, 18)
    best_score = 1000000000.0
    best_tx = float(np.mean(xy[:, 0])) - 0.12045
    best_ty = float(np.mean(xy[:, 1])) - 0.01705
    best_yaw = 0.0
    cx_mean = float(np.mean(xy_coarse[:, 0]))
    cy_mean = float(np.mean(xy_coarse[:, 1]))
    for yaw in np.linspace(-1.31, 1.31, 51):
        yw = float(yaw)
        c = math.cos(yw)
        s = math.sin(yw)
        rx = c * xy_coarse[:, 0] + s * xy_coarse[:, 1]
        ry = -s * xy_coarse[:, 0] + c * xy_coarse[:, 1]
        x_lo = float(np.percentile(rx, 1))
        x_hi = float(np.percentile(rx, 99))
        y_lo = float(np.percentile(ry, 1))
        y_hi = float(np.percentile(ry, 99))
        loc_candidates = [(0.5 * (x_lo + x_hi) - 0.1, 0.5 * (y_lo + y_hi) - 0.0375), (c * cx_mean + s * cy_mean - 0.12045, -s * cx_mean + c * cy_mean - 0.01705)]
        for lx0, ly0 in loc_candidates:
            tx = c * lx0 - s * ly0
            ty = s * lx0 + c * ly0
            sc = score_l_pose(tx, ty, yw, xy_coarse, model_coarse)
            if sc < best_score:
                best_score = sc
                best_tx = tx
                best_ty = ty
                best_yaw = yw
    step_xy = 0.008
    step_yaw = 0.05
    best_score = score_l_pose(best_tx, best_ty, best_yaw, xy_fine, model_fine)
    for round_idx in range(9):
        improved = True
        tries = 0
        while improved and tries < 4:
            improved = False
            tries += 1
            cur_tx = best_tx
            cur_ty = best_ty
            cur_yaw = best_yaw
            for dx in (-step_xy, 0.0, step_xy):
                for dy in (-step_xy, 0.0, step_xy):
                    for dyaw in (-step_yaw, 0.0, step_yaw):
                        if dx == 0.0 and dy == 0.0 and (dyaw == 0.0):
                            continue
                        sc = score_l_pose(cur_tx + dx, cur_ty + dy, cur_yaw + dyaw, xy_fine, model_fine)
                        if sc < best_score:
                            best_score = sc
                            best_tx = cur_tx + dx
                            best_ty = cur_ty + dy
                            best_yaw = cur_yaw + dyaw
                            improved = True
        step_xy *= 0.5
        step_yaw *= 0.5
    return (np.array([best_tx, best_ty, tool_z], dtype=float), norm_angle(best_yaw))

def perceive(robot, ctx):

    def norm_a(a):
        return math.atan2(math.sin(a), math.cos(a))

    def make_model(nx_s, ny_s, nx_h, ny_h, include_perim):
        xs = np.linspace(0.002, 0.148, nx_s)
        ys = np.linspace(-0.023, 0.023, ny_s)
        gx, gy = np.meshgrid(xs, ys)
        shaft = np.column_stack((gx.ravel(), gy.ravel()))
        xh = np.linspace(0.152, 0.198, nx_h)
        yh = np.linspace(-0.023, 0.098, ny_h)
        hx, hy = np.meshgrid(xh, yh)
        head = np.column_stack((hx.ravel(), hy.ravel()))
        parts = [shaft, head]
        if include_perim:
            e1 = np.column_stack((np.linspace(0.0, 0.2, 29), np.full(29, -0.025)))
            e2 = np.column_stack((np.full(19, 0.2), np.linspace(-0.025, 0.1, 19)))
            e3 = np.column_stack((np.linspace(0.2, 0.15, 8), np.full(8, 0.1)))
            e4 = np.column_stack((np.full(11, 0.15), np.linspace(0.1, 0.025, 11)))
            e5 = np.column_stack((np.linspace(0.15, 0.0, 22), np.full(22, 0.025)))
            e6 = np.column_stack((np.full(8, 0.0), np.linspace(0.025, -0.025, 8)))
            parts.extend([e1, e2, e3, e4, e5, e6])
        return np.vstack(parts)

    def make_segments():
        raw = np.array([[0.0, -0.025, 0.2, -0.025, 0.0, -1.0], [0.2, -0.025, 0.2, 0.1, 1.0, 0.0], [0.2, 0.1, 0.15, 0.1, 0.0, 1.0], [0.15, 0.1, 0.15, 0.025, -1.0, 0.0], [0.15, 0.025, 0.0, 0.025, 0.0, 1.0], [0.0, 0.025, 0.0, -0.025, -1.0, 0.0]], dtype=float)
        ax = raw[:, 0]
        ay = raw[:, 1]
        dx = raw[:, 2] - ax
        dy = raw[:, 3] - ay
        lengths = np.hypot(dx, dy)
        ux = dx / lengths
        uy = dy / lengths
        nx = raw[:, 4]
        ny = raw[:, 5]
        return (ax, ay, ux, uy, lengths, nx, ny)

    def voxel_ds_xy(xy, cell):
        if len(xy) == 0:
            return xy
        min_x = float(np.min(xy[:, 0]))
        min_y = float(np.min(xy[:, 1]))
        ix = np.floor((xy[:, 0] - min_x) / cell).astype(np.int64)
        iy = np.floor((xy[:, 1] - min_y) / cell).astype(np.int64)
        stride = int(np.max(iy)) + 10
        keys = ix * stride + iy
        uniq, inv, cnt = np.unique(keys, return_inverse=True, return_counts=True)
        sx = np.bincount(inv, weights=xy[:, 0], minlength=len(cnt)) / cnt
        sy = np.bincount(inv, weights=xy[:, 1], minlength=len(cnt)) / cnt
        return np.column_stack((sx, sy))

    def filter_clusters(pts_in, cell, keep_radius, min_comp_pts):
        if len(pts_in) == 0:
            return pts_in
        min_x = float(np.min(pts_in[:, 0]))
        min_y = float(np.min(pts_in[:, 1]))
        ix = np.floor((pts_in[:, 0] - min_x) / cell).astype(np.int64)
        iy = np.floor((pts_in[:, 1] - min_y) / cell).astype(np.int64)
        stride = int(np.max(iy)) + 10
        keys = ix * stride + iy
        uniq_keys, inv, cnt = np.unique(keys, return_inverse=True, return_counts=True)
        key_to_cid = {}
        c_coords = []
        for cid in range(len(uniq_keys)):
            k = int(uniq_keys[cid])
            key_to_cid[k] = cid
            c_coords.append((k // stride, k % stride))
        visited = np.zeros(len(uniq_keys), dtype=bool)
        comps = []
        for start in range(len(uniq_keys)):
            if visited[start]:
                continue
            visited[start] = True
            queue = [start]
            comp = []
            while queue:
                cid = queue.pop()
                comp.append(cid)
                cx, cy = c_coords[cid]
                for dx in (-1, 0, 1):
                    for dy in (-1, 0, 1):
                        if dx == 0 and dy == 0:
                            continue
                        nb_key = (cx + dx) * stride + (cy + dy)
                        nb = key_to_cid.get(nb_key)
                        if nb is not None and (not visited[nb]):
                            visited[nb] = True
                            queue.append(nb)
            total_pts = int(np.sum(cnt[comp]))
            comps.append((total_pts, comp))
        if not comps:
            return pts_in
        comps.sort(key=lambda item: item[0], reverse=True)
        best_total, best_cids = comps[0]
        keep_cid = np.zeros(len(uniq_keys), dtype=bool)
        keep_cid[best_cids] = True
        if keep_radius > 0.0 and len(comps) > 1:
            best_mask = keep_cid[inv]
            best_center = np.median(pts_in[best_mask, :2], axis=0)
            min_keep = max(min_comp_pts, int(0.05 * best_total))
            for comp_total, comp_cids in comps[1:]:
                if comp_total < min_keep:
                    continue
                tmp_mask = np.zeros(len(uniq_keys), dtype=bool)
                tmp_mask[comp_cids] = True
                c_pts = pts_in[tmp_mask[inv], :2]
                dists = np.linalg.norm(c_pts - best_center[np.newaxis, :], axis=1)
                if float(np.min(dists)) <= keep_radius:
                    keep_cid[comp_cids] = True
        return pts_in[keep_cid[inv]]

    def extract_top_face(pts_in):
        z_vals = pts_in[:, 2]
        z_lo_p = float(np.percentile(z_vals, 2))
        z_hi_p = float(np.percentile(z_vals, 98))
        if z_hi_p - z_lo_p <= 0.02:
            tool_z = float(np.median(z_vals) - 0.025)
            return (pts_in, tool_z)
        z_top_est = float(np.percentile(z_vals, 95))
        band_lo = z_top_est - 0.022
        band_hi = z_top_est + 0.012
        band = z_vals[(z_vals >= band_lo) & (z_vals <= band_hi)]
        if len(band) >= 10:
            n_bins = max(4, int(math.ceil((band_hi - band_lo) / 0.003)))
            hist, edges = np.histogram(band, bins=n_bins, range=(band_lo, band_hi))
            peak_idx = int(np.argmax(hist))
            z_peak = 0.5 * float(edges[peak_idx] + edges[peak_idx + 1])
        else:
            z_peak = z_top_est
        above_tbl = pts_in[(z_vals >= z_peak - 0.055) & (z_vals <= z_peak + 0.015)]
        if len(above_tbl) < 15:
            above_tbl = pts_in
        all_span = float(np.linalg.norm(np.ptp(above_tbl[:, :2], axis=0)))
        for tol_dn in (0.008, 0.012, 0.016, 0.022):
            cand = pts_in[(z_vals >= z_peak - tol_dn) & (z_vals <= z_peak + 0.012)]
            if len(cand) >= 20:
                c_span = float(np.linalg.norm(np.ptp(cand[:, :2], axis=0)))
                if c_span >= 0.78 * all_span and c_span >= 0.14:
                    tool_z = float(np.median(cand[:, 2]) - 0.025)
                    return (cand, tool_z)
        cand_z = pts_in[(z_vals >= z_peak - 0.012) & (z_vals <= z_peak + 0.012)]
        if len(cand_z) >= 8:
            tool_z = float(np.median(cand_z[:, 2]) - 0.025)
        else:
            tool_z = float(z_peak - 0.025)
        return (above_tbl, tool_z)

    def extract_boundary_points(xy, cell):
        if len(xy) < 60:
            return (np.empty((0, 2), dtype=float), 0)
        min_x = float(np.min(xy[:, 0]))
        min_y = float(np.min(xy[:, 1]))
        ix = np.floor((xy[:, 0] - min_x) / cell).astype(np.int64)
        iy = np.floor((xy[:, 1] - min_y) / cell).astype(np.int64)
        nx_g = int(np.max(ix)) + 1
        ny_g = int(np.max(iy)) + 1
        if nx_g < 4 or ny_g < 4 or nx_g > 200 or (ny_g > 200):
            return (np.empty((0, 2), dtype=float), 0)
        grid = np.zeros((nx_g + 2, ny_g + 2), dtype=bool)
        grid[ix + 1, iy + 1] = True
        nb8 = grid[:-2, :-2].astype(np.int8) + grid[:-2, 1:-1] + grid[:-2, 2:] + grid[1:-1, :-2] + grid[1:-1, 2:] + grid[2:, :-2] + grid[2:, 1:-1] + grid[2:, 2:]
        filled = grid.copy()
        filled[1:-1, 1:-1] = grid[1:-1, 1:-1] | (nb8 >= 7)
        nb4 = filled[:-2, 1:-1].astype(np.int8) + filled[2:, 1:-1] + filled[1:-1, :-2] + filled[1:-1, 2:]
        inner_occ = filled[1:-1, 1:-1]
        is_boundary = inner_occ & (nb4 < 4)
        n_interior = int(np.sum(inner_occ & (nb4 == 4)))
        pt_is_bnd = is_boundary[ix, iy]
        bnd_xy = xy[pt_is_bnd]
        if len(bnd_xy) < 20:
            return (np.empty((0, 2), dtype=float), n_interior)
        b_ix = ix[pt_is_bnd]
        b_iy = iy[pt_is_bnd]
        stride = ny_g + 10
        keys = b_ix * stride + b_iy
        uniq, inv, cnt = np.unique(keys, return_inverse=True, return_counts=True)
        sx = np.bincount(inv, weights=bnd_xy[:, 0], minlength=len(cnt)) / cnt
        sy = np.bincount(inv, weights=bnd_xy[:, 1], minlength=len(cnt)) / cnt
        return (np.column_stack((sx, sy)), n_interior)

    def dist_sq_l(px, py):
        d1x = np.maximum(np.maximum(0.0 - px, px - 0.2), 0.0)
        d1y = np.maximum(np.maximum(-0.025 - py, py - 0.025), 0.0)
        d1sq = d1x * d1x + d1y * d1y
        d2x = np.maximum(np.maximum(0.15 - px, px - 0.2), 0.0)
        d2y = np.maximum(np.maximum(0.0 - py, py - 0.1), 0.0)
        d2sq = d2x * d2x + d2y * d2y
        return np.minimum(d1sq, d2sq)

    def mean_d_out(tx, ty, yaw, xy_ds, cap_d):
        c = math.cos(yaw)
        s = math.sin(yaw)
        dx = xy_ds[:, 0] - tx
        dy = xy_ds[:, 1] - ty
        lx = c * dx + s * dy
        ly = -s * dx + c * dy
        return float(np.mean(np.minimum(np.sqrt(dist_sq_l(lx, ly)), cap_d)))

    def score_pose(tx, ty, yaw, xy_ds, model_xy, cap_d, out_w):
        c = math.cos(yaw)
        s = math.sin(yaw)
        dx = xy_ds[:, 0] - tx
        dy = xy_ds[:, 1] - ty
        lx = c * dx + s * dy
        ly = -s * dx + c * dy
        d_out = np.minimum(np.sqrt(dist_sq_l(lx, ly)), cap_d)
        diff_x = model_xy[:, 0:1] - lx[np.newaxis, :]
        diff_y = model_xy[:, 1:2] - ly[np.newaxis, :]
        d_m2p = np.minimum(np.sqrt(np.min(diff_x * diff_x + diff_y * diff_y, axis=1)), cap_d)
        return float(out_w * np.mean(d_out) + np.mean(d_m2p))

    def refine_pose(tx, ty, yaw, xy_ds, model_xy, cap_d, out_w, step_xy, step_yaw, rounds):
        pivots = ((0.1204545, 0.0170455), (0.03, 0.0), (0.175, 0.0375))
        best_tx = tx
        best_ty = ty
        best_yaw = yaw
        best_sc = score_pose(best_tx, best_ty, best_yaw, xy_ds, model_xy, cap_d, out_w)
        for rnd in range(rounds):
            improved = True
            iters = 0
            while improved and iters < 7:
                improved = False
                iters += 1
                cur_tx = best_tx
                cur_ty = best_ty
                cur_yaw = best_yaw
                c0 = math.cos(cur_yaw)
                s0 = math.sin(cur_yaw)
                for ldx, ldy in ((step_xy, 0.0), (-step_xy, 0.0), (0.0, step_xy), (0.0, -step_xy)):
                    ntx = cur_tx + c0 * ldx - s0 * ldy
                    nty = cur_ty + s0 * ldx + c0 * ldy
                    sc = score_pose(ntx, nty, cur_yaw, xy_ds, model_xy, cap_d, out_w)
                    if sc < best_sc:
                        best_sc = sc
                        best_tx = ntx
                        best_ty = nty
                        best_yaw = cur_yaw
                        improved = True
                for px_l, py_l in pivots:
                    pw_x = cur_tx + c0 * px_l - s0 * py_l
                    pw_y = cur_ty + s0 * px_l + c0 * py_l
                    for dyaw in (step_yaw, -step_yaw):
                        ny = cur_yaw + dyaw
                        cn = math.cos(ny)
                        sn = math.sin(ny)
                        ntx = pw_x - (cn * px_l - sn * py_l)
                        nty = pw_y - (sn * px_l + cn * py_l)
                        sc = score_pose(ntx, nty, ny, xy_ds, model_xy, cap_d, out_w)
                        if sc < best_sc:
                            best_sc = sc
                            best_tx = ntx
                            best_ty = nty
                            best_yaw = ny
                            improved = True
            step_xy *= 0.5
            step_yaw *= 0.5
        return (best_sc, best_tx, best_ty, norm_a(best_yaw))

    def gn_boundary_refine(tx, ty, yaw, bnd_xy, segs):
        ax, ay, ux, uy, lengths, nx, ny = segs
        cur_tx = tx
        cur_ty = ty
        cur_yaw = yaw
        huber = 0.004
        max_r = 0.015
        corner_margin = 0.003
        for it in range(15):
            c = math.cos(cur_yaw)
            s = math.sin(cur_yaw)
            dx = bnd_xy[:, 0] - cur_tx
            dy = bnd_xy[:, 1] - cur_ty
            lx = c * dx + s * dy
            ly = -s * dx + c * dy
            rx = lx[:, np.newaxis] - ax[np.newaxis, :]
            ry = ly[:, np.newaxis] - ay[np.newaxis, :]
            t_proj = rx * ux[np.newaxis, :] + ry * uy[np.newaxis, :]
            t_clamp = np.clip(t_proj, 0.0, lengths[np.newaxis, :])
            cx_p = ax[np.newaxis, :] + t_clamp * ux[np.newaxis, :]
            cy_p = ay[np.newaxis, :] + t_clamp * uy[np.newaxis, :]
            d_sq = (lx[:, np.newaxis] - cx_p) ** 2 + (ly[:, np.newaxis] - cy_p) ** 2
            best_k = np.argmin(d_sq, axis=1)
            idx_arr = np.arange(len(bnd_xy))
            t_best = t_proj[idx_arr, best_k]
            l_best = lengths[best_k]
            r_best = rx[idx_arr, best_k] * nx[best_k] + ry[idx_arr, best_k] * ny[best_k]
            abs_r = np.abs(r_best)
            valid = (t_best >= corner_margin) & (t_best <= l_best - corner_margin) & (abs_r <= max_r)
            if int(np.sum(valid)) < 15:
                break
            lx_v = lx[valid]
            ly_v = ly[valid]
            nx_v = nx[best_k[valid]]
            ny_v = ny[best_k[valid]]
            r_v = r_best[valid]
            ar_v = abs_r[valid]
            w_v = np.where(ar_v <= huber, 1.0, huber / np.maximum(ar_v, 1e-09))
            j0 = -nx_v
            j1 = -ny_v
            j2 = ly_v * nx_v - lx_v * ny_v
            j_mat = np.column_stack((j0, j1, j2))
            jw = j_mat * w_v[:, np.newaxis]
            h_mat = jw.T @ j_mat + np.diag([0.0001, 0.0001, 1e-06])
            rhs = -jw.T @ r_v
            if abs(float(np.linalg.det(h_mat))) < 1e-12:
                break
            delta = np.linalg.solve(h_mat, rhs)
            dlx = float(np.clip(delta[0], -0.005, 0.005))
            dly = float(np.clip(delta[1], -0.005, 0.005))
            dth = float(np.clip(delta[2], -0.04, 0.04))
            cur_tx += c * dlx - s * dly
            cur_ty += s * dlx + c * dly
            cur_yaw = norm_a(cur_yaw + dth)
            if abs(dlx) < 1e-05 and abs(dly) < 1e-05 and (abs(dth) < 0.0001):
                break
        return (cur_tx, cur_ty, norm_a(cur_yaw))

    def collect_seeds(cand_list, max_seeds):
        cand_list.sort(key=lambda item: item[0])
        seeds = []
        for item in cand_list:
            sc, tx, ty, yw = item
            distinct = True
            for ps, ptx, pty, pyw in seeds:
                if abs(norm_a(yw - pyw)) <= 0.14 and math.hypot(tx - ptx, ty - pty) <= 0.025:
                    distinct = False
                    break
            if distinct:
                seeds.append(item)
                if len(seeds) >= max_seeds:
                    break
        return seeds

    def eval_yaws(yaw_arr, xy_coarse, model_coarse, coarse_cap, out_w, cx_mean, cy_mean, cx_med, cy_med, p_lo, p_hi):
        c_loc_x = 0.1204545
        c_loc_y = 0.0170455
        results = []
        for yaw in yaw_arr:
            yw = float(yaw)
            c = math.cos(yw)
            s = math.sin(yw)
            rx = c * xy_coarse[:, 0] + s * xy_coarse[:, 1]
            ry = -s * xy_coarse[:, 0] + c * xy_coarse[:, 1]
            x_lo = float(np.percentile(rx, p_lo))
            x_hi = float(np.percentile(rx, p_hi))
            y_lo = float(np.percentile(ry, p_lo))
            y_hi = float(np.percentile(ry, p_hi))
            rcx = c * cx_mean + s * cy_mean
            rcy = -s * cx_mean + c * cy_mean
            rmx = c * cx_med + s * cy_med
            rmy = -s * cx_med + c * cy_med
            loc_cands = ((0.5 * (x_lo + x_hi) - 0.1, 0.5 * (y_lo + y_hi) - 0.0375), (rcx - c_loc_x, rcy - c_loc_y), (rmx - c_loc_x, rmy - c_loc_y), (x_hi - 0.2, y_hi - 0.1), (x_hi - 0.15, y_hi - 0.1), (x_lo, y_lo + 0.025), (x_hi - 0.2, y_lo + 0.025))
            best_yaw_sc = 1000000000.0
            best_yaw_tx = 0.0
            best_yaw_ty = 0.0
            for lx0, ly0 in loc_cands:
                tx = c * lx0 - s * ly0
                ty = s * lx0 + c * ly0
                sc = score_pose(tx, ty, yw, xy_coarse, model_coarse, coarse_cap, out_w)
                if sc < best_yaw_sc:
                    best_yaw_sc = sc
                    best_yaw_tx = tx
                    best_yaw_ty = ty
            results.append((best_yaw_sc, best_yaw_tx, best_yaw_ty, yw))
        return results

    def fit_tool(pts_in):
        finite = np.all(np.isfinite(pts_in), axis=1)
        pts = pts_in[finite]
        if len(pts) < 10:
            return None
        pts = filter_clusters(pts, 0.03, 0.26, 8)
        if len(pts) < 10:
            return None
        z_med = float(np.median(pts[:, 2]))
        pts_z = pts[np.abs(pts[:, 2] - z_med) < 0.08]
        if len(pts_z) >= 10:
            pts = pts_z
        pts = filter_clusters(pts, 0.03, 0.26, 8)
        if len(pts) < 10:
            return None
        use_pts, tool_z = extract_top_face(pts)
        xy_raw = use_pts[:, :2]
        xy_coarse = voxel_ds_xy(xy_raw, 0.008)
        xy_med = voxel_ds_xy(xy_raw, 0.0055)
        xy_fine = voxel_ds_xy(xy_raw, 0.0035)
        if len(xy_coarse) < 8:
            xy_raw = pts[:, :2]
            xy_coarse = voxel_ds_xy(xy_raw, 0.008)
            xy_med = voxel_ds_xy(xy_raw, 0.0055)
            xy_fine = voxel_ds_xy(xy_raw, 0.0035)
        if len(xy_coarse) < 5:
            return None
        model_coarse = make_model(10, 4, 4, 8, False)
        model_med = make_model(13, 5, 5, 10, False)
        model_fine = make_model(15, 5, 5, 11, True)
        cx_mean = float(np.mean(xy_coarse[:, 0]))
        cy_mean = float(np.mean(xy_coarse[:, 1]))
        cx_med = float(np.median(xy_coarse[:, 0]))
        cy_med = float(np.median(xy_coarse[:, 1]))
        p_lo = 2 if len(xy_coarse) >= 50 else 1
        p_hi = 100 - p_lo
        coarse_cap = 0.04
        out_w = 1.2
        in_limit = 1.18
        in_yaws = np.linspace(-in_limit, in_limit, 69)
        out_neg = np.linspace(-math.pi, -in_limit - 0.08, 19)
        out_pos = np.linspace(in_limit + 0.08, math.pi - 0.08, 19)
        out_yaws = np.concatenate((out_neg, out_pos))
        in_list = eval_yaws(in_yaws, xy_coarse, model_coarse, coarse_cap, out_w, cx_mean, cy_mean, cx_med, cy_med, p_lo, p_hi)
        out_list = eval_yaws(out_yaws, xy_coarse, model_coarse, coarse_cap, out_w, cx_mean, cy_mean, cx_med, cy_med, p_lo, p_hi)
        in_seeds = collect_seeds(in_list, 4)
        out_seeds = collect_seeds(out_list, 2)
        if not in_seeds and (not out_seeds):
            return None
        med_cap = 0.025 if len(xy_med) >= 30 else 0.035
        polish_cap = 0.015 if len(xy_fine) >= 30 else 0.03
        best_in = (1000000000.0, 0.0, 0.0, 0.0)
        for sc, tx, ty, yw in in_seeds:
            res = refine_pose(tx, ty, yw, xy_med, model_med, med_cap, out_w, 0.008, 0.04, 4)
            if res[0] < best_in[0]:
                best_in = res
        best_out = (1000000000.0, 0.0, 0.0, 0.0)
        for sc, tx, ty, yw in out_seeds:
            res = refine_pose(tx, ty, yw, xy_med, model_med, med_cap, out_w, 0.008, 0.04, 4)
            if res[0] < best_out[0]:
                best_out = res
        if best_out[0] < 0.45 * best_in[0] and best_out[0] < best_in[0] - 0.002:
            chosen = best_out
        else:
            chosen = best_in
        final_sc, best_tx, best_ty, best_yaw = refine_pose(chosen[1], chosen[2], chosen[3], xy_fine, model_fine, polish_cap, out_w, 0.004, 0.02, 5)
        bnd_xy, n_interior = extract_boundary_points(xy_raw, 0.003)
        if len(bnd_xy) >= 25 and n_interior >= 15:
            segs = make_segments()
            gn_tx, gn_ty, gn_yaw = gn_boundary_refine(best_tx, best_ty, best_yaw, bnd_xy, segs)
            if math.hypot(gn_tx - best_tx, gn_ty - best_ty) <= 0.02 and abs(norm_a(gn_yaw - best_yaw)) <= 0.12:
                prev_d_out = mean_d_out(best_tx, best_ty, best_yaw, xy_fine, polish_cap)
                gn_d_out = mean_d_out(gn_tx, gn_ty, gn_yaw, xy_fine, polish_cap)
                gn_sc = score_pose(gn_tx, gn_ty, gn_yaw, xy_fine, model_fine, polish_cap, out_w)
                if gn_d_out <= prev_d_out + 0.001 and gn_sc <= final_sc + 0.0015:
                    best_tx = gn_tx
                    best_ty = gn_ty
                    best_yaw = gn_yaw
        return (np.array([best_tx, best_ty, tool_z], dtype=float), norm_a(best_yaw))
    cube_res = robot.find_color('blue')
    if cube_res is not None:
        c_arr = np.array(cube_res[0], dtype=float)
        if c_arr.shape == (3,) and np.all(np.isfinite(c_arr)):
            ctx['cube_xyz'] = c_arr
            ctx['cube_yaw'] = float(cube_res[1])
    if 'cube_xyz' not in ctx:
        b_raw = robot.color_points('blue')
        if b_raw is not None:
            b_pts = np.asarray(b_raw, dtype=float)
            if b_pts.ndim == 2 and b_pts.shape[1] >= 3 and (len(b_pts) >= 5):
                b_pts = b_pts[np.all(np.isfinite(b_pts[:, :3]), axis=1), :3]
                b_pts = filter_clusters(b_pts, 0.025, 0.0, 4)
                if len(b_pts) >= 5:
                    bz = float(np.percentile(b_pts[:, 2], 95) - 0.02)
                    ctx['cube_xyz'] = np.array([float(np.median(b_pts[:, 0])), float(np.median(b_pts[:, 1])), bz], dtype=float)
                    ctx['cube_yaw'] = 0.0
    tool_xyz = None
    tool_yaw = None
    raw_pts = robot.color_points('red')
    if raw_pts is not None:
        pts = np.asarray(raw_pts, dtype=float)
        if pts.ndim == 2 and pts.shape[1] >= 3 and (len(pts) >= 10):
            fit = fit_tool(pts[:, :3])
            if fit is not None:
                tool_xyz, tool_yaw = fit
    if tool_xyz is None:
        red_res = robot.find_color('red')
        if red_res is not None:
            r_xyz = np.array(red_res[0], dtype=float)
            r_yaw = norm_a(float(red_res[1]))
            c = math.cos(r_yaw)
            s = math.sin(r_yaw)
            ox = float(r_xyz[0]) - (c * 0.1204545 - s * 0.0170455)
            oy = float(r_xyz[1]) - (s * 0.1204545 + c * 0.0170455)
            tool_xyz = np.array([ox, oy, 0.025], dtype=float)
            tool_yaw = r_yaw
    if tool_xyz is not None and tool_yaw is not None:
        ctx['tool_xyz'] = tool_xyz
        ctx['tool_yaw'] = float(tool_yaw)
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
    hover_levels = [z_grasp + 0.1, z_grasp + 0.075]
    delta_candidates = [0.08, 0.0, 0.16, 0.24, -0.08, 0.35, -0.15]
    pocket_candidates = [(0.112, 0.0625), (0.116, 0.0625), (0.12, 0.0625), (0.124, 0.0625), (0.112, 0.058)]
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
    if 'cube_xyz' not in ctx:
        return

    def wrap_a(a):
        return math.atan2(math.sin(a), math.cos(a))

    def tcp_for_local(cube_xy_val, gx_val, lx_val, ly_val, phi_val):
        c_val = math.cos(phi_val)
        s_val = math.sin(phi_val)
        rx_val = lx_val - gx_val
        ry_val = ly_val
        return (float(cube_xy_val[0]) - (c_val * rx_val - s_val * ry_val), float(cube_xy_val[1]) - (s_val * rx_val + c_val * ry_val))

    def try_lower_and_record(tx, ty, phi_val, yaw_val, lx_val, hover_list, hook_list, slide_xy=None, slide_lx=None):
        for zh in hover_list:
            if not robot.move([tx, ty, zh], yaw_val):
                continue
            for zk in hook_list:
                if robot.move([tx, ty, zk], yaw_val):
                    if slide_xy is not None and slide_lx is not None:
                        sx, sy = slide_xy
                        if robot.move([sx, sy, zk], yaw_val):
                            ctx['hook_tcp_xy'] = np.array([sx, sy], dtype=float)
                            ctx['hook_phi'] = phi_val
                            ctx['hook_yaw_cmd'] = yaw_val
                            ctx['hook_z'] = zk
                            ctx['hook_lx_c'] = slide_lx
                            return True
                    ctx['hook_tcp_xy'] = np.array([tx, ty], dtype=float)
                    ctx['hook_phi'] = phi_val
                    ctx['hook_yaw_cmd'] = yaw_val
                    ctx['hook_z'] = zk
                    ctx['hook_lx_c'] = lx_val
                    return True
            break
        return False
    base_xy = np.asarray(ctx.get('base_xy', np.array([-0.615, 0.0])), dtype=float)
    cube_xy = np.asarray(ctx['cube_xyz'][:2], dtype=float)
    gx_local = float(ctx.get('grasp_x_local', 0.04))
    z_grasp = float(ctx.get('z_grasp', 0.027))
    grip_offset = float(ctx.get('grip_yaw_offset', 0.0))
    vec = cube_xy - base_xy
    phi_radial = math.atan2(float(vec[1]), float(vec[0]))
    base_z_hook = max(z_grasp + 0.008, 0.032)
    z_hook_levels = [base_z_hook]
    for z_add in (0.006, 0.012):
        z_cand = base_z_hook + z_add
        if z_cand <= 0.052:
            z_hook_levels.append(z_cand)
    hover_levels = [max(z_grasp + 0.1, 0.115), max(z_grasp + 0.08, 0.095), max(z_grasp + 0.068, 0.085)]
    tier1_pockets = [(0.112, 0.0625), (0.106, 0.0625), (0.116, 0.0625)]
    tier1_deltas = [0.08, 0.0, 0.14, -0.06, 0.2, -0.14]
    tried = set()
    for lx_c, ly_c in tier1_pockets:
        for delta in tier1_deltas:
            key = (lx_c, ly_c, delta)
            if key in tried:
                continue
            tried.add(key)
            phi = wrap_a(phi_radial + delta)
            yaw_cmd = wrap_a(phi + grip_offset)
            tcp_x, tcp_y = tcp_for_local(cube_xy, gx_local, lx_c, ly_c, phi)
            lx_drop = lx_c - 0.02
            if lx_drop >= 0.065:
                drop_x, drop_y = tcp_for_local(cube_xy, gx_local, lx_drop, ly_c, phi)
                if try_lower_and_record(drop_x, drop_y, phi, yaw_cmd, lx_drop, hover_levels, z_hook_levels, slide_xy=(tcp_x, tcp_y), slide_lx=lx_c):
                    return
            if try_lower_and_record(tcp_x, tcp_y, phi, yaw_cmd, lx_c, hover_levels, z_hook_levels):
                return
    tier2_pockets = [(0.112, 0.0625), (0.118, 0.0625), (0.124, 0.0625), (0.127, 0.0625), (0.112, 0.056), (0.118, 0.056), (0.124, 0.052), (0.112, 0.068), (0.118, 0.068)]
    tier2_deltas = [0.0, 0.08, -0.08, 0.16, -0.18, 0.26, -0.28, 0.36, -0.38, 0.48, -0.5, -0.62, -0.72]
    tier2_cands = []
    for lx_c, ly_c in tier2_pockets:
        for delta in tier2_deltas:
            key = (lx_c, ly_c, delta)
            if key in tried:
                continue
            tried.add(key)
            phi = wrap_a(phi_radial + delta)
            yaw_cmd = wrap_a(phi + grip_offset)
            tcp_x, tcp_y = tcp_for_local(cube_xy, gx_local, lx_c, ly_c, phi)
            dist_base = math.hypot(tcp_x - float(base_xy[0]), tcp_y - float(base_xy[1]))
            tier2_cands.append((dist_base, lx_c, ly_c, phi, yaw_cmd, tcp_x, tcp_y))
    tier2_cands.sort(key=lambda item: item[0])
    for dist_base, lx_c, ly_c, phi, yaw_cmd, tcp_x, tcp_y in tier2_cands:
        if try_lower_and_record(tcp_x, tcp_y, phi, yaw_cmd, lx_c, hover_levels, z_hook_levels):
            return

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
    if dist < 1e-06:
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
    gap = max(0.0, 0.15 - lx_c - 0.02)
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
    check = robot.find_color('blue')
    if check is not None:
        new_cube = np.array(check[0], dtype=float)
        if float(np.linalg.norm(new_cube[:2] - base_xy)) >= 0.56:
            ctx['cube_xyz'] = new_cube
            if execute_hook(robot, ctx):
                execute_pull(robot, ctx)