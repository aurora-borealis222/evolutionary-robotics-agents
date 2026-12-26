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
        n_u = len(cnt)
        sx = np.bincount(inv, weights=xy[:, 0], minlength=n_u) / cnt
        sy = np.bincount(inv, weights=xy[:, 1], minlength=n_u) / cnt
        return np.column_stack((sx, sy))

    def filter_clusters(pts_in, cell, keep_radius, min_comp_pts):
        if len(pts_in) == 0:
            return pts_in
        min_x = float(np.min(pts_in[:, 0]))
        min_y = float(np.min(pts_in[:, 1]))
        ix = np.floor((pts_in[:, 0] - min_x) / cell).astype(np.int64)
        iy = np.floor((pts_in[:, 1] - min_y) / cell).astype(np.int64)
        cells = {}
        ix_list = ix.tolist()
        iy_list = iy.tolist()
        for idx in range(len(ix_list)):
            key = (ix_list[idx], iy_list[idx])
            bucket = cells.get(key)
            if bucket is None:
                cells[key] = [idx]
            else:
                bucket.append(idx)
        visited = set()
        comps = []
        for start in cells:
            if start in visited:
                continue
            visited.add(start)
            queue = [start]
            comp = []
            while queue:
                cx, cy = queue.pop()
                comp.extend(cells[cx, cy])
                for dx in (-1, 0, 1):
                    for dy in (-1, 0, 1):
                        if dx == 0 and dy == 0:
                            continue
                        nb = (cx + dx, cy + dy)
                        if nb in cells and nb not in visited:
                            visited.add(nb)
                            queue.append(nb)
            comps.append(comp)
        if not comps:
            return pts_in
        comps.sort(key=len, reverse=True)
        best_comp = comps[0]
        if keep_radius <= 0.0:
            return pts_in[np.array(best_comp, dtype=np.int64)]
        best_pts = pts_in[np.array(best_comp, dtype=np.int64)]
        best_center = np.median(best_pts[:, :2], axis=0)
        keep_indices = list(best_comp)
        min_keep = max(min_comp_pts, int(0.05 * len(best_comp)))
        for comp in comps[1:]:
            if len(comp) < min_keep:
                continue
            c_pts = pts_in[np.array(comp, dtype=np.int64)]
            dists = np.linalg.norm(c_pts[:, :2] - best_center[np.newaxis, :], axis=1)
            if float(np.min(dists)) <= keep_radius:
                keep_indices.extend(comp)
        return pts_in[np.array(keep_indices, dtype=np.int64)]

    def extract_top_face(pts_in, half_h, min_span):
        z_vals = pts_in[:, 2]
        z_lo_p = float(np.percentile(z_vals, 2))
        z_hi_p = float(np.percentile(z_vals, 98))
        if z_hi_p - z_lo_p <= 0.018:
            center_z = float(np.median(z_vals) - half_h)
            return (pts_in, center_z)
        h_lo = max(z_lo_p - 0.005, z_hi_p - 0.085)
        h_hi = z_hi_p + 0.008
        if h_hi <= h_lo + 0.006:
            h_lo = z_lo_p
            h_hi = z_hi_p
        n_bins = max(4, int(math.ceil((h_hi - h_lo) / 0.003)))
        hist, edges = np.histogram(z_vals, bins=n_bins, range=(h_lo, h_hi))
        max_cnt = int(np.max(hist))
        thresh = max(5, int(0.3 * max_cnt))
        qual = np.where(hist >= thresh)[0]
        if len(qual) > 0:
            peak_idx = int(qual[-1])
        else:
            peak_idx = int(np.argmax(hist))
        z_peak = 0.5 * float(edges[peak_idx] + edges[peak_idx + 1])
        top_band = pts_in[(z_vals >= z_peak - 0.01) & (z_vals <= z_peak + 0.01)]
        if len(top_band) >= 6:
            center_z = float(np.median(top_band[:, 2]) - half_h)
        else:
            center_z = float(z_peak - half_h)
        above_tbl = pts_in[(z_vals >= z_peak - 2.0 * half_h - 0.008) & (z_vals <= z_peak + 0.012)]
        if len(above_tbl) < 12:
            above_tbl = pts_in
        all_span = float(np.linalg.norm(np.ptp(above_tbl[:, :2], axis=0)))
        for tol_dn in (0.008, 0.012, 0.016):
            cand = pts_in[(z_vals >= z_peak - tol_dn) & (z_vals <= z_peak + 0.012)]
            if len(cand) >= 16:
                c_span = float(np.linalg.norm(np.ptp(cand[:, :2], axis=0)))
                if c_span >= 0.78 * all_span and c_span >= min_span:
                    center_z = float(np.median(cand[:, 2]) - half_h)
                    return (cand, center_z)
        return (above_tbl, center_z)

    def make_l_model(nx_s, ny_s, nx_h, ny_h):
        xs = np.linspace(0.002, 0.148, nx_s)
        ys = np.linspace(-0.023, 0.023, ny_s)
        gx, gy = np.meshgrid(xs, ys)
        shaft = np.column_stack((gx.ravel(), gy.ravel()))
        xh = np.linspace(0.152, 0.198, nx_h)
        yh = np.linspace(-0.023, 0.098, ny_h)
        hx, hy = np.meshgrid(xh, yh)
        head = np.column_stack((hx.ravel(), hy.ravel()))
        return np.vstack((shaft, head))

    def make_l_mask(cell):
        x0 = -0.04
        y0 = -0.065
        nx = int(math.ceil((0.24 - x0) / cell))
        ny = int(math.ceil((0.14 - y0) / cell))
        xs = x0 + (np.arange(nx) + 0.5) * cell
        ys = y0 + (np.arange(ny) + 0.5) * cell
        gx, gy = np.meshgrid(xs, ys, indexing='ij')
        in_shaft = (gx >= 0.0) & (gx <= 0.2) & (gy >= -0.025) & (gy <= 0.025)
        in_hook = (gx >= 0.15) & (gx <= 0.2) & (gy >= 0.0) & (gy <= 0.1)
        mask = (in_shaft | in_hook).ravel()
        return (x0, y0, nx, ny, mask, int(np.count_nonzero(mask)))

    def dist_sq_l(px, py):
        d1x = np.maximum(np.maximum(0.0 - px, px - 0.2), 0.0)
        d1y = np.maximum(np.maximum(-0.025 - py, py - 0.025), 0.0)
        d1sq = d1x * d1x + d1y * d1y
        d2x = np.maximum(np.maximum(0.15 - px, px - 0.2), 0.0)
        d2y = np.maximum(np.maximum(0.0 - py, py - 0.1), 0.0)
        d2sq = d2x * d2x + d2y * d2y
        return np.minimum(d1sq, d2sq)

    def iou_metrics(tx, ty, yaw, xy_ds, x0, y0, cell, nx, ny, l_mask, l_total):
        c = math.cos(yaw)
        s = math.sin(yaw)
        dx = xy_ds[:, 0] - tx
        dy = xy_ds[:, 1] - ty
        lx = c * dx + s * dy
        ly = -s * dx + c * dy
        ix = np.floor((lx - x0) / cell).astype(np.int64)
        iy = np.floor((ly - y0) / cell).astype(np.int64)
        in_b = (ix >= 0) & (ix < nx) & (iy >= 0) & (iy < ny)
        oob = int(len(lx) - np.count_nonzero(in_b))
        flat = ix[in_b] * ny + iy[in_b]
        occ = np.zeros(len(l_mask), dtype=bool)
        occ[flat] = True
        tp = int(np.count_nonzero(occ & l_mask))
        fp = int(np.count_nonzero(occ & ~l_mask)) + oob
        denom = l_total + fp
        iou = float(tp) / denom if denom > 0 else 0.0
        d_out = np.sqrt(np.minimum(dist_sq_l(lx, ly), 0.0016))
        mean_out = float(np.mean(d_out))
        return (1.0 - iou + 18.0 * mean_out, iou, mean_out)

    def chamfer_score(tx, ty, yaw, xy_ds, model_xy, cap_d, out_w):
        c = math.cos(yaw)
        s = math.sin(yaw)
        dx = xy_ds[:, 0] - tx
        dy = xy_ds[:, 1] - ty
        lx = c * dx + s * dy
        ly = -s * dx + c * dy
        cap_sq = cap_d * cap_d
        d_out = np.sqrt(np.minimum(dist_sq_l(lx, ly), cap_sq))
        diff_x = model_xy[:, 0:1] - lx[np.newaxis, :]
        diff_y = model_xy[:, 1:2] - ly[np.newaxis, :]
        d_m2p_sq = np.min(diff_x * diff_x + diff_y * diff_y, axis=1)
        d_m2p = np.sqrt(np.minimum(d_m2p_sq, cap_sq))
        return float(out_w * np.mean(d_out) + np.mean(d_m2p))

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

    def eval_yaws_iou(yaw_arr, xy_ds, x0, y0, cell, nx, ny, l_mask, l_total, cx_mean, cy_mean, cx_med, cy_med, p_lo, p_hi):
        c_loc_x = 0.1204545
        c_loc_y = 0.0170455
        results = []
        for yaw in yaw_arr:
            yw = float(yaw)
            c = math.cos(yw)
            s = math.sin(yw)
            rx = c * xy_ds[:, 0] + s * xy_ds[:, 1]
            ry = -s * xy_ds[:, 0] + c * xy_ds[:, 1]
            x_lo = float(np.percentile(rx, p_lo))
            x_hi = float(np.percentile(rx, p_hi))
            y_lo = float(np.percentile(ry, p_lo))
            y_hi = float(np.percentile(ry, p_hi))
            rcx = c * cx_mean + s * cy_mean
            rcy = -s * cx_mean + c * cy_mean
            rmx = c * cx_med + s * cy_med
            rmy = -s * cx_med + c * cy_med
            loc_cands = [(0.5 * (x_lo + x_hi) - 0.1, 0.5 * (y_lo + y_hi) - 0.0375), (rcx - c_loc_x, rcy - c_loc_y), (rmx - c_loc_x, rmy - c_loc_y), (x_hi - 0.2, y_hi - 0.1), (x_lo, y_lo + 0.025), (x_hi - 0.2, y_lo + 0.025)]
            shaft_mask = rx < x_lo + 0.13
            if int(np.count_nonzero(shaft_mask)) >= 5:
                y_shaft_med = float(np.median(ry[shaft_mask]))
                loc_cands.append((x_lo, y_shaft_med))
                loc_cands.append((x_hi - 0.2, y_shaft_med))
            best_sc = 1000000000.0
            best_tx = 0.0
            best_ty = 0.0
            for lx0, ly0 in loc_cands:
                tx = c * lx0 - s * ly0
                ty = s * lx0 + c * ly0
                sc, iou_val, m_out = iou_metrics(tx, ty, yw, xy_ds, x0, y0, cell, nx, ny, l_mask, l_total)
                if sc < best_sc:
                    best_sc = sc
                    best_tx = tx
                    best_ty = ty
            results.append((best_sc, best_tx, best_ty, yw))
        return results

    def refine_pose(tx, ty, yaw, xy_ds, model_xy, cap_d, out_w, step_xy, step_yaw, rounds):
        pivots = ((0.1204545, 0.0170455), (0.0, 0.0), (0.075, 0.0), (0.175, 0.0375))
        best_tx = tx
        best_ty = ty
        best_yaw = yaw
        best_sc = chamfer_score(best_tx, best_ty, best_yaw, xy_ds, model_xy, cap_d, out_w)
        for rnd in range(rounds):
            improved = True
            iters = 0
            while improved and iters < 8:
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
                    sc = chamfer_score(ntx, nty, cur_yaw, xy_ds, model_xy, cap_d, out_w)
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
                        sc = chamfer_score(ntx, nty, ny, xy_ds, model_xy, cap_d, out_w)
                        if sc < best_sc:
                            best_sc = sc
                            best_tx = ntx
                            best_ty = nty
                            best_yaw = ny
                            improved = True
            step_xy *= 0.5
            step_yaw *= 0.5
        return (best_sc, best_tx, best_ty, norm_a(best_yaw))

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
        use_pts, tool_z = extract_top_face(pts, 0.025, 0.14)
        xy_coarse = voxel_ds_xy(use_pts[:, :2], 0.008)
        xy_fine = voxel_ds_xy(use_pts[:, :2], 0.005)
        if len(xy_coarse) < 8:
            xy_coarse = voxel_ds_xy(pts[:, :2], 0.008)
        if len(xy_coarse) < 8:
            xy_coarse = pts[:, :2]
        if len(xy_fine) < 8:
            xy_fine = voxel_ds_xy(pts[:, :2], 0.005)
        if len(xy_fine) < 8:
            xy_fine = pts[:, :2]
        if len(xy_coarse) < 5:
            return None
        cell_mask = 0.01
        x0, y0, nx, ny, l_mask, l_total = make_l_mask(cell_mask)
        model_fine = make_l_model(15, 5, 5, 11)
        cx_mean = float(np.mean(xy_coarse[:, 0]))
        cy_mean = float(np.mean(xy_coarse[:, 1]))
        cx_med = float(np.median(xy_coarse[:, 0]))
        cy_med = float(np.median(xy_coarse[:, 1]))
        p_lo = 2 if len(xy_coarse) >= 50 else 1
        p_hi = 100 - p_lo
        in_limit = 1.15
        in_yaws = np.linspace(-in_limit, in_limit, 117)
        in_list = eval_yaws_iou(in_yaws, xy_coarse, x0, y0, cell_mask, nx, ny, l_mask, l_total, cx_mean, cy_mean, cx_med, cy_med, p_lo, p_hi)
        in_seeds = collect_seeds(in_list, 6)
        if not in_seeds:
            return None
        out_w = 1.5
        fine_cap = 0.03 if len(xy_fine) >= 30 else 0.04
        polish_cap = 0.018 if len(xy_fine) >= 30 else 0.03
        best_in = (1000000000.0, 0.0, 0.0, 0.0)
        for sc, tx, ty, yw in in_seeds:
            res = refine_pose(tx, ty, yw, xy_fine, model_fine, fine_cap, out_w, 0.008, 0.035, 5)
            if res[0] < best_in[0]:
                best_in = res
        chosen = best_in
        chk_sc, chk_iou, chk_out = iou_metrics(best_in[1], best_in[2], best_in[3], xy_fine, x0, y0, cell_mask, nx, ny, l_mask, l_total)
        if chk_out > 0.01 or chk_iou < 0.55:
            out_neg = np.linspace(-math.pi, -in_limit - 0.04, 60)
            out_pos = np.linspace(in_limit + 0.04, math.pi - 0.04, 60)
            out_yaws = np.concatenate((out_neg, out_pos))
            out_list = eval_yaws_iou(out_yaws, xy_coarse, x0, y0, cell_mask, nx, ny, l_mask, l_total, cx_mean, cy_mean, cx_med, cy_med, p_lo, p_hi)
            out_seeds = collect_seeds(out_list, 4)
            best_out = (1000000000.0, 0.0, 0.0, 0.0)
            for sc, tx, ty, yw in out_seeds:
                res = refine_pose(tx, ty, yw, xy_fine, model_fine, fine_cap, out_w, 0.008, 0.035, 5)
                if res[0] < best_out[0]:
                    best_out = res
            if best_out[0] < 0.6 * best_in[0] and best_out[0] < best_in[0] - 0.002:
                chosen = best_out
        final_sc, best_tx, best_ty, best_yaw = refine_pose(chosen[1], chosen[2], chosen[3], xy_fine, model_fine, polish_cap, out_w, 0.004, 0.018, 5)
        return (np.array([best_tx, best_ty, tool_z], dtype=float), norm_a(best_yaw))
    cube_res = robot.find_color('blue')
    if cube_res is not None:
        c_arr = np.array(cube_res[0], dtype=float)
        if c_arr.shape == (3,) and np.all(np.isfinite(c_arr)):
            ctx['cube_xyz'] = c_arr
            ctx['cube_yaw'] = float(cube_res[1])
    b_raw = robot.color_points('blue')
    if b_raw is not None:
        b_pts = np.asarray(b_raw, dtype=float)
        if b_pts.ndim == 2 and b_pts.shape[1] >= 3 and (len(b_pts) >= 5):
            b_pts = b_pts[np.all(np.isfinite(b_pts[:, :3]), axis=1), :3]
            b_pts = filter_clusters(b_pts, 0.025, 0.0, 4)
            if len(b_pts) >= 12:
                b_top, b_cz = extract_top_face(b_pts, 0.02, 0.026)
                b_ds = voxel_ds_xy(b_top[:, :2], 0.005)
                if len(b_ds) >= 6:
                    b_span = np.ptp(b_ds, axis=0)
                    if float(np.min(b_span)) >= 0.026 and float(np.max(b_span)) <= 0.065:
                        c_cand = np.array([float(np.mean(b_ds[:, 0])), float(np.mean(b_ds[:, 1])), b_cz], dtype=float)
                        if 'cube_xyz' not in ctx or float(np.linalg.norm(c_cand[:2] - ctx['cube_xyz'][:2])) <= 0.035:
                            ctx['cube_xyz'] = c_cand
                            if 'cube_yaw' not in ctx:
                                ctx['cube_yaw'] = 0.0
            if 'cube_xyz' not in ctx and len(b_pts) >= 5:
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