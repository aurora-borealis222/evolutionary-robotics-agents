def norm_angle(a):
    return math.atan2(math.sin(a), math.cos(a))


def make_l_model(nx_s, ny_s, nx_h, ny_h):
    xs = np.linspace(0.001, 0.149, nx_s)
    ys = np.linspace(-0.024, 0.024, ny_s)
    gx, gy = np.meshgrid(xs, ys)
    shaft = np.column_stack((gx.ravel(), gy.ravel()))
    xh = np.linspace(0.151, 0.199, nx_h)
    yh = np.linspace(-0.024, 0.099, ny_h)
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


def prune_isolated_2d(xy, radius, min_neighbors):
    if len(xy) < 15:
        return xy
    dx = xy[:, 0:1] - xy[np.newaxis, :, 0]
    dy = xy[:, 1:2] - xy[np.newaxis, :, 1]
    dsq = dx * dx + dy * dy
    cnt = np.sum(dsq <= radius * radius, axis=1)
    kept = xy[cnt >= min_neighbors]
    if len(kept) >= 12:
        return kept
    return xy


def connected_components_2d(xy, cell):
    min_x = float(np.min(xy[:, 0]))
    min_y = float(np.min(xy[:, 1]))
    ix = np.floor((xy[:, 0] - min_x) / cell).astype(np.int64)
    iy = np.floor((xy[:, 1] - min_y) / cell).astype(np.int64)
    stride = int(np.max(iy)) + 10
    keys = ix * stride + iy
    uniq, inv, cnt = np.unique(keys, return_inverse=True, return_counts=True)
    key_to_node = {}
    for idx in range(len(uniq)):
        key_to_node[int(uniq[idx])] = idx

    visited = np.zeros(len(uniq), dtype=bool)
    comps = []
    offsets = (
        (-1, -1), (-1, 0), (-1, 1),
        (0, -1),           (0, 1),
        (1, -1),  (1, 0),  (1, 1),
    )
    for start in range(len(uniq)):
        if visited[start]:
            continue
        stack = [start]
        visited[start] = True
        nodes = []
        weight = 0
        while len(stack) > 0:
            node = stack.pop()
            nodes.append(node)
            weight += int(cnt[node])
            k = int(uniq[node])
            nx0 = k // stride
            ny0 = k % stride
            for dx, dy in offsets:
                nx1 = nx0 + dx
                ny1 = ny0 + dy
                if nx1 < 0 or ny1 < 0 or ny1 >= stride:
                    continue
                nk = nx1 * stride + ny1
                nbr = key_to_node.get(nk)
                if nbr is not None and not visited[nbr]:
                    visited[nbr] = True
                    stack.append(nbr)
        comps.append((weight, nodes))
    return inv, len(uniq), comps


def keep_largest_component_2d(xy, cell):
    if len(xy) < 20:
        return np.ones(len(xy), dtype=bool)
    inv, n_nodes, comps = connected_components_2d(xy, cell)
    if len(comps) == 0:
        return np.ones(len(xy), dtype=bool)
    comps.sort(key=lambda item: item[0], reverse=True)
    keep_node = np.zeros(n_nodes, dtype=bool)
    for node in comps[0][1]:
        keep_node[node] = True
    return keep_node[inv]


def keep_tool_components_2d(xy, cell):
    if len(xy) < 20:
        return np.ones(len(xy), dtype=bool)
    inv, n_nodes, comps = connected_components_2d(xy, cell)
    if len(comps) <= 1:
        return np.ones(len(xy), dtype=bool)
    comps.sort(key=lambda item: item[0], reverse=True)
    keep_node = np.zeros(n_nodes, dtype=bool)
    for node in comps[0][1]:
        keep_node[node] = True
    main_mask = keep_node[inv]
    main_xy = xy[main_mask]
    if len(main_xy) == 0:
        return np.ones(len(xy), dtype=bool)
    main_center = np.mean(main_xy, axis=0)
    main_ds = voxel_downsample_2d(main_xy, 0.015)

    for weight, nodes in comps[1:]:
        if weight < 6:
            continue
        c_node = np.zeros(n_nodes, dtype=bool)
        for node in nodes:
            c_node[node] = True
        c_xy = xy[c_node[inv]]
        c_center = np.mean(c_xy, axis=0)
        if float(np.linalg.norm(c_center - main_center)) > 0.24:
            continue
        c_ds = voxel_downsample_2d(c_xy, 0.015)
        diff_x = c_ds[:, 0:1] - main_ds[np.newaxis, :, 0]
        diff_y = c_ds[:, 1:2] - main_ds[np.newaxis, :, 1]
        min_d = math.sqrt(float(np.min(diff_x * diff_x + diff_y * diff_y)))
        if min_d <= 0.14:
            for node in nodes:
                keep_node[node] = True
    return keep_node[inv]


def find_top_z_and_slice(pts):
    z_vals = pts[:, 2]
    z_lo = float(np.min(z_vals))
    z_hi = float(np.max(z_vals))
    if z_hi - z_lo < 0.006:
        z_top = float(np.median(z_vals))
        return z_top, pts

    bin_w = 0.002
    n_bins = max(2, min(100, int(math.ceil((z_hi - z_lo) / bin_w))))
    hist, edges = np.histogram(z_vals, bins=n_bins, range=(z_lo, z_hi))
    peak_max = int(np.max(hist))
    thresh = max(5, int(0.20 * peak_max))

    top_bin = int(np.argmax(hist))
    found_hi = False
    for b_idx in range(n_bins - 1, -1, -1):
        if int(hist[b_idx]) >= thresh:
            if not found_hi:
                top_bin = b_idx
                found_hi = True
            elif int(hist[b_idx]) >= int(hist[top_bin]):
                top_bin = b_idx
            else:
                break
    z_mode = 0.5 * float(edges[top_bin] + edges[top_bin + 1])

    tight_pts = pts[(z_vals >= z_mode - 0.005) & (z_vals <= z_mode + 0.006)]
    if len(tight_pts) >= 12:
        z_top = float(np.median(tight_pts[:, 2]))
    else:
        med_pts = pts[(z_vals >= z_mode - 0.009) & (z_vals <= z_mode + 0.010)]
        if len(med_pts) >= 12:
            z_top = float(np.median(med_pts[:, 2]))
        else:
            z_top = z_mode

    top_pts = pts[(z_vals >= z_top - 0.009) & (z_vals <= z_top + 0.009)]
    if len(top_pts) < 25:
        top_pts = pts[(z_vals >= z_top - 0.013) & (z_vals <= z_top + 0.013)]
    return z_top, top_pts


def principal_extents_2d(xy):
    if len(xy) < 5:
        return 0.0, 0.0
    centered = xy - np.mean(xy, axis=0, keepdims=True)
    cov = np.dot(centered.T, centered) / len(xy)
    evals, evecs = np.linalg.eigh(cov)
    proj = np.dot(centered, evecs)
    e0 = float(np.percentile(proj[:, 1], 99) - np.percentile(proj[:, 1], 1))
    e1 = float(np.percentile(proj[:, 0], 99) - np.percentile(proj[:, 0], 1))
    return e0, e1


def dist_to_l_sq(px, py):
    d1x = np.maximum(np.maximum(0.0 - px, px - 0.2), 0.0)
    d1y = np.maximum(np.maximum(-0.025 - py, py - 0.025), 0.0)
    d1sq = d1x * d1x + d1y * d1y
    d2x = np.maximum(np.maximum(0.15 - px, px - 0.2), 0.0)
    d2y = np.maximum(np.maximum(0.0 - py, py - 0.1), 0.0)
    d2sq = d2x * d2x + d2y * d2y
    return np.minimum(d1sq, d2sq)


def closest_points_on_l(px, py):
    q1x = np.clip(px, 0.0, 0.2)
    q1y = np.clip(py, -0.025, 0.025)
    d1sq = (px - q1x) * (px - q1x) + (py - q1y) * (py - q1y)

    q2x = np.clip(px, 0.15, 0.2)
    q2y = np.clip(py, 0.0, 0.1)
    d2sq = (px - q2x) * (px - q2x) + (py - q2y) * (py - q2y)

    use_1 = d1sq <= d2sq
    qx = np.where(use_1, q1x, q2x)
    qy = np.where(use_1, q1y, q2y)
    dsq = np.where(use_1, d1sq, d2sq)
    return qx, qy, dsq


def score_l_local(lx, ly, model_xy, cap_sq, w_out):
    d_out_sq = np.minimum(dist_to_l_sq(lx, ly), cap_sq)
    diff_x = model_xy[:, 0:1] - lx[np.newaxis, :]
    diff_y = model_xy[:, 1:2] - ly[np.newaxis, :]
    d_m2p_sq = np.minimum(np.min(diff_x * diff_x + diff_y * diff_y, axis=1), cap_sq)
    return float(w_out * np.mean(d_out_sq) + np.mean(d_m2p_sq))


def score_l_centered(cx, cy, yaw, xy_ds, model_xy, cap_sq, w_out, cx_loc, cy_loc):
    c = math.cos(yaw)
    s = math.sin(yaw)
    dx = xy_ds[:, 0] - cx
    dy = xy_ds[:, 1] - cy
    lx = c * dx + s * dy + cx_loc
    ly = -s * dx + c * dy + cy_loc
    return score_l_local(lx, ly, model_xy, cap_sq, w_out)


def refine_pose_centered(cx, cy, yaw, xy_ds, model_xy, cap_sq, w_out, step_xy, step_yaw, n_rounds, cx_loc, cy_loc, max_yaw):
    best_cx = cx
    best_cy = cy
    best_yaw = yaw
    best_score = score_l_centered(best_cx, best_cy, best_yaw, xy_ds, model_xy, cap_sq, w_out, cx_loc, cy_loc)
    dirs = (
        (1, 0, 0), (-1, 0, 0),
        (0, 1, 0), (0, -1, 0),
        (0, 0, 1), (0, 0, -1),
        (1, 1, 0), (1, -1, 0), (-1, 1, 0), (-1, -1, 0),
        (1, 0, 1), (-1, 0, 1), (1, 0, -1), (-1, 0, -1),
        (0, 1, 1), (0, -1, 1), (0, 1, -1), (0, -1, -1),
    )
    wrap_yaw = max_yaw > math.pi
    for round_idx in range(n_rounds):
        improved = True
        tries = 0
        while improved and tries < 8:
            improved = False
            tries += 1
            cur_cx = best_cx
            cur_cy = best_cy
            cur_yaw = best_yaw
            for dx_s, dy_s, dw_s in dirs:
                ncx = cur_cx + dx_s * step_xy
                ncy = cur_cy + dy_s * step_xy
                nyaw = cur_yaw + dw_s * step_yaw
                if wrap_yaw:
                    nyaw = norm_angle(nyaw)
                elif abs(nyaw) > max_yaw:
                    continue
                sc = score_l_centered(ncx, ncy, nyaw, xy_ds, model_xy, cap_sq, w_out, cx_loc, cy_loc)
                if sc < best_score:
                    best_score = sc
                    best_cx = ncx
                    best_cy = ncy
                    best_yaw = nyaw
                    improved = True
        step_xy *= 0.5
        step_yaw *= 0.5
    return best_score, best_cx, best_cy, best_yaw


def icp_refine_centered(cx, cy, yaw, xy_pts, model_xy, cap_sq, w_out, n_iters, cx_loc, cy_loc, max_yaw):
    c0 = math.cos(yaw)
    s0 = math.sin(yaw)
    cur_tx = float(cx) - (c0 * cx_loc - s0 * cy_loc)
    cur_ty = float(cy) - (s0 * cx_loc + c0 * cy_loc)
    cur_yaw = float(yaw)
    init_score = score_l_centered(cx, cy, yaw, xy_pts, model_xy, cap_sq, w_out, cx_loc, cy_loc)

    if len(xy_pts) < 8:
        return init_score, cx, cy, yaw

    wrap_yaw = max_yaw > math.pi
    inv_n_data = 1.0 / float(len(xy_pts))
    inv_n_mod = 1.0 / float(len(model_xy))

    for it in range(n_iters):
        frac = float(it) / max(1, n_iters - 1)
        scale = 0.028 * (1.0 - frac) + 0.007 * frac
        scale_sq = scale * scale

        c = math.cos(cur_yaw)
        s = math.sin(cur_yaw)

        dx = xy_pts[:, 0] - cur_tx
        dy = xy_pts[:, 1] - cur_ty
        lx = c * dx + s * dy
        ly = -s * dx + c * dy
        qx_l, qy_l, d_out_sq = closest_points_on_l(lx, ly)
        cw_x = cur_tx + c * qx_l - s * qy_l
        cw_y = cur_ty + s * qx_l + c * qy_l
        w_data = (w_out * inv_n_data) / (1.0 + d_out_sq / scale_sq)

        mw_x = cur_tx + c * model_xy[:, 0] - s * model_xy[:, 1]
        mw_y = cur_ty + s * model_xy[:, 0] + c * model_xy[:, 1]
        diff_x = mw_x[:, np.newaxis] - xy_pts[np.newaxis, :, 0]
        diff_y = mw_y[:, np.newaxis] - xy_pts[np.newaxis, :, 1]
        dsq_mat = diff_x * diff_x + diff_y * diff_y
        nn_idx = np.argmin(dsq_mat, axis=1)
        d_m2p_sq = dsq_mat[np.arange(len(model_xy)), nn_idx]
        w_mod = inv_n_mod / (1.0 + d_m2p_sq / scale_sq)

        src = np.vstack((np.column_stack((cw_x, cw_y)), np.column_stack((mw_x, mw_y))))
        dst = np.vstack((xy_pts, xy_pts[nn_idx]))
        wt = np.concatenate((w_data, w_mod))
        w_sum = float(np.sum(wt))
        if w_sum < 1e-8:
            break

        src_mean = np.sum(wt[:, np.newaxis] * src, axis=0) / w_sum
        dst_mean = np.sum(wt[:, np.newaxis] * dst, axis=0) / w_sum
        ds = src - src_mean
        dd = dst - dst_mean
        cc = float(np.sum(wt * (ds[:, 0] * dd[:, 0] + ds[:, 1] * dd[:, 1])))
        ss = float(np.sum(wt * (ds[:, 0] * dd[:, 1] - ds[:, 1] * dd[:, 0])))
        alpha = math.atan2(ss, cc)
        if abs(alpha) > 0.25:
            alpha = 0.25 if alpha > 0.0 else -0.25

        new_yaw = cur_yaw + alpha
        if wrap_yaw:
            new_yaw = norm_angle(new_yaw)
        elif abs(new_yaw) > max_yaw:
            alpha = max(-max_yaw, min(max_yaw, new_yaw)) - cur_yaw
            new_yaw = cur_yaw + alpha

        ca = math.cos(alpha)
        sa = math.sin(alpha)
        dt_x = float(dst_mean[0] - (ca * src_mean[0] - sa * src_mean[1]))
        dt_y = float(dst_mean[1] - (sa * src_mean[0] + ca * src_mean[1]))
        new_tx = float(ca * cur_tx - sa * cur_ty + dt_x)
        new_ty = float(sa * cur_tx + ca * cur_ty + dt_y)

        step_t = math.hypot(new_tx - cur_tx, new_ty - cur_ty)
        if step_t > 0.04:
            ratio = 0.04 / step_t
            new_tx = cur_tx + (new_tx - cur_tx) * ratio
            new_ty = cur_ty + (new_ty - cur_ty) * ratio

        cur_tx = new_tx
        cur_ty = new_ty
        cur_yaw = new_yaw
        if step_t < 1e-4 and abs(alpha) < 1e-4:
            break

    cf = math.cos(cur_yaw)
    sf = math.sin(cur_yaw)
    icp_cx = cur_tx + (cf * cx_loc - sf * cy_loc)
    icp_cy = cur_ty + (sf * cx_loc + cf * cy_loc)
    icp_score = score_l_centered(icp_cx, icp_cy, cur_yaw, xy_pts, model_xy, cap_sq, w_out, cx_loc, cy_loc)
    if icp_score < init_score:
        return icp_score, icp_cx, icp_cy, cur_yaw
    return init_score, cx, cy, yaw


def select_distinct_seeds(cands, max_seeds, yaw_tol, xy_tol):
    seeds = []
    for item in cands:
        if len(seeds) == 0:
            seeds.append(item)
            continue
        is_distinct = True
        for prev in seeds:
            if abs(norm_angle(item[3] - prev[3])) < yaw_tol and math.hypot(item[1] - prev[1], item[2] - prev[2]) < xy_tol:
                is_distinct = False
                break
        if is_distinct:
            seeds.append(item)
        if len(seeds) >= max_seeds:
            break
    return seeds


def fit_l_shape_xy(xy, yaw_list, max_yaw):
    xy_coarse = voxel_downsample_2d(xy, 0.011)
    xy_coarse = prune_isolated_2d(xy_coarse, 0.028, 3)
    xy_mid = voxel_downsample_2d(xy, 0.008)
    xy_mid = prune_isolated_2d(xy_mid, 0.022, 3)
    xy_fine = voxel_downsample_2d(xy, 0.0055)
    xy_fine = prune_isolated_2d(xy_fine, 0.018, 3)
    if len(xy_fine) > 450:
        xy_fine = xy_mid
    if len(xy_coarse) < 8 or len(xy_fine) < 8:
        return None

    cx_loc = 0.120454545
    cy_loc = 0.017045455

    model_coarse = make_l_model(11, 4, 4, 9)
    model_mid = make_l_model(14, 5, 5, 11)
    model_fine = make_l_model(18, 6, 6, 15)

    p_mean = np.mean(xy_coarse, axis=0)
    p_med = np.median(xy_coarse, axis=0)
    mx = float(p_mean[0])
    my = float(p_mean[1])
    dx_m = float(p_med[0])
    dy_m = float(p_med[1])

    cap_coarse = 0.048 * 0.048
    cap_coarse_tight = 0.026 * 0.026
    cap_mid = 0.028 * 0.028
    cap_fine = 0.015 * 0.015
    cap_tight = 0.008 * 0.008

    cands_wide = []
    cands_tight = []
    for yw in yaw_list:
        c = math.cos(yw)
        s = math.sin(yw)
        rx = c * xy_coarse[:, 0] + s * xy_coarse[:, 1]
        ry = -s * xy_coarse[:, 0] + c * xy_coarse[:, 1]
        x_lo0 = float(np.min(rx))
        x_hi0 = float(np.max(rx))
        y_lo0 = float(np.min(ry))
        y_hi0 = float(np.max(ry))
        x_lo1 = float(np.percentile(rx, 1))
        x_hi1 = float(np.percentile(rx, 99))
        y_lo1 = float(np.percentile(ry, 1))
        y_hi1 = float(np.percentile(ry, 99))
        x_lo2 = float(np.percentile(rx, 3))
        x_hi2 = float(np.percentile(rx, 97))
        y_lo2 = float(np.percentile(ry, 3))
        y_hi2 = float(np.percentile(ry, 97))
        mean_lx = c * mx + s * my
        mean_ly = -s * mx + c * my
        med_lx = c * dx_m + s * dy_m
        med_ly = -s * dx_m + c * dy_m
        loc_candidates = (
            (0.5 * (x_lo0 + x_hi0) - 0.1, 0.5 * (y_lo0 + y_hi0) - 0.0375),
            (0.5 * (x_lo1 + x_hi1) - 0.1, 0.5 * (y_lo1 + y_hi1) - 0.0375),
            (0.5 * (x_lo2 + x_hi2) - 0.1, 0.5 * (y_lo2 + y_hi2) - 0.0375),
            (mean_lx - cx_loc, mean_ly - cy_loc),
            (med_lx - cx_loc, med_ly - cy_loc),
            (x_hi1 - 0.2, y_hi1 - 0.1),
            (x_hi1 - 0.2, y_lo1 + 0.025),
            (x_lo1, y_lo1 + 0.025),
            (x_lo1, y_hi1 - 0.1),
            (x_hi0 - 0.2, y_hi0 - 0.1),
            (x_hi0 - 0.2, y_lo0 + 0.025),
            (0.5 * (x_lo1 + x_hi1) - 0.1, y_lo1 + 0.025),
            (x_hi1 - 0.2, 0.5 * (y_lo1 + y_hi1) - 0.0375),
        )
        best_w_sc = 1e9
        best_w_lx = 0.0
        best_w_ly = 0.0
        best_t_sc = 1e9
        best_t_lx = 0.0
        best_t_ly = 0.0
        for lx0, ly0 in loc_candidates:
            lx_c = rx - lx0
            ly_c = ry - ly0
            d_out = dist_to_l_sq(lx_c, ly_c)
            diff_x = model_coarse[:, 0:1] - lx_c[np.newaxis, :]
            diff_y = model_coarse[:, 1:2] - ly_c[np.newaxis, :]
            d_m2p = np.min(diff_x * diff_x + diff_y * diff_y, axis=1)
            sc_w = float(1.6 * np.mean(np.minimum(d_out, cap_coarse)) + np.mean(np.minimum(d_m2p, cap_coarse)))
            if sc_w < best_w_sc:
                best_w_sc = sc_w
                best_w_lx = lx0
                best_w_ly = ly0
            sc_t = float(1.5 * np.mean(np.minimum(d_out, cap_coarse_tight)) + np.mean(np.minimum(d_m2p, cap_coarse_tight)))
            if sc_t < best_t_sc:
                best_t_sc = sc_t
                best_t_lx = lx0
                best_t_ly = ly0
        cx_w = c * (best_w_lx + cx_loc) - s * (best_w_ly + cy_loc)
        cy_w = s * (best_w_lx + cx_loc) + c * (best_w_ly + cy_loc)
        cands_wide.append((best_w_sc, cx_w, cy_w, yw))
        cx_t = c * (best_t_lx + cx_loc) - s * (best_t_ly + cy_loc)
        cy_t = s * (best_t_lx + cx_loc) + c * (best_t_ly + cy_loc)
        cands_tight.append((best_t_sc, cx_t, cy_t, yw))

    cands_wide.sort(key=lambda item: item[0])
    cands_tight.sort(key=lambda item: item[0])
    seeds = select_distinct_seeds(cands_wide, 8, 0.06, 0.016)
    extra_seeds = select_distinct_seeds(cands_tight, 4, 0.06, 0.016)
    for item in extra_seeds:
        is_distinct = True
        for prev in seeds:
            if abs(norm_angle(item[3] - prev[3])) < 0.06 and math.hypot(item[1] - prev[1], item[2] - prev[2]) < 0.016:
                is_distinct = False
                break
        if is_distinct:
            seeds.append(item)

    refined_mid = []
    for sc0, cx0, cy0, yw0 in seeds:
        sc, rcx, rcy, ryw = refine_pose_centered(
            cx0, cy0, yw0, xy_mid, model_mid, cap_mid, 1.5, 0.010, 0.04, 5, cx_loc, cy_loc, max_yaw
        )
        refined_mid.append((sc, rcx, rcy, ryw))

    refined_mid.sort(key=lambda item: item[0])
    mid_seeds = select_distinct_seeds(refined_mid, 5, 0.04, 0.012)

    refined_fine = []
    for sc0, cx0, cy0, yw0 in mid_seeds:
        sc_i, icx, icy, iyw = icp_refine_centered(
            cx0, cy0, yw0, xy_fine, model_fine, cap_fine, 1.35, 16, cx_loc, cy_loc, max_yaw
        )
        sc_r, rcx, rcy, ryw = refine_pose_centered(
            icx, icy, iyw, xy_fine, model_fine, cap_fine, 1.25, 0.004, 0.018, 5, cx_loc, cy_loc, max_yaw
        )
        refined_fine.append((sc_r, rcx, rcy, ryw))

    refined_fine.sort(key=lambda item: item[0])
    best_score = 1e9
    best_cx = refined_fine[0][1]
    best_cy = refined_fine[0][2]
    best_yaw = refined_fine[0][3]
    for sc0, cx0, cy0, yw0 in refined_fine[:3]:
        sc_t, rcx, rcy, ryw = icp_refine_centered(
            cx0, cy0, yw0, xy_fine, model_fine, cap_tight, 1.2, 12, cx_loc, cy_loc, max_yaw
        )
        sc_t, rcx, rcy, ryw = refine_pose_centered(
            rcx, rcy, ryw, xy_fine, model_fine, cap_tight, 1.2, 0.002, 0.008, 5, cx_loc, cy_loc, max_yaw
        )
        if sc_t < best_score:
            best_score = sc_t
            best_cx = rcx
            best_cy = rcy
            best_yaw = ryw

    best_yaw = norm_angle(best_yaw)
    cb = math.cos(best_yaw)
    sb = math.sin(best_yaw)
    tx = best_cx - (cb * cx_loc - sb * cy_loc)
    ty = best_cy - (sb * cx_loc + cb * cy_loc)
    return best_score, tx, ty, best_yaw


def build_yaw_list_from_pca(xy, max_yaw):
    p_mean = np.mean(xy, axis=0)
    centered_c = xy - p_mean[np.newaxis, :]
    cov = np.dot(centered_c.T, centered_c) / max(1, len(xy))
    evals, evecs = np.linalg.eigh(cov)
    major = evecs[:, int(np.argmax(evals))]
    pca_yaw = math.atan2(float(major[1]), float(major[0]))
    extras = []
    for k in (-2, -1, 0, 1, 2):
        for off in (-0.20, 0.0, 0.20):
            cy_cand = norm_angle(pca_yaw + k * 0.5 * math.pi + off)
            if max_yaw > math.pi or abs(cy_cand) <= max_yaw:
                extras.append(cy_cand)
    return extras


def fit_tool_pose(pts, approx_xy):
    finite = np.all(np.isfinite(pts), axis=1)
    pts = pts[finite]
    if len(pts) < 10:
        return None

    table_mask = (pts[:, 2] >= -0.05) & (pts[:, 2] <= 0.14)
    if int(np.sum(table_mask)) >= 12:
        pts = pts[table_mask]

    if approx_xy is not None:
        r_approx = np.linalg.norm(pts[:, :2] - approx_xy[np.newaxis, :], axis=1)
        near = pts[r_approx < 0.35]
        if len(near) >= 12:
            pts = near
    else:
        med_xy = np.median(pts[:, :2], axis=0)
        r_xy = np.linalg.norm(pts[:, :2] - med_xy[np.newaxis, :], axis=1)
        near = pts[r_xy < 0.40]
        if len(near) >= 12:
            pts = near

    if len(pts) < 10:
        return None

    comp_mask = keep_tool_components_2d(pts[:, :2], 0.025)
    if int(np.sum(comp_mask)) >= 12:
        pts = pts[comp_mask]

    med_z = float(np.median(pts[:, 2]))
    pts = pts[np.abs(pts[:, 2] - med_z) < 0.08]
    if len(pts) < 10:
        return None

    z_top, top_pts = find_top_z_and_slice(pts)
    tool_z = float(z_top - 0.025)
    if tool_z < 0.010 or tool_z > 0.045:
        tool_z = 0.025

    prism_pts = pts[(pts[:, 2] >= z_top - 0.056) & (pts[:, 2] <= z_top + 0.012)]
    prism_xy = prism_pts[:, :2] if len(prism_pts) >= 15 else pts[:, :2]

    use_top = False
    if len(top_pts) >= 25:
        top_xy_cand = top_pts[:, :2]
        top_comp = keep_tool_components_2d(top_xy_cand, 0.025)
        if int(np.sum(top_comp)) >= 20:
            top_xy_cand = top_xy_cand[top_comp]
        t_e0, t_e1 = principal_extents_2d(top_xy_cand)
        p_e0, p_e1 = principal_extents_2d(prism_xy)
        if t_e0 >= 0.14 and t_e0 >= p_e0 - 0.015 and t_e1 >= p_e1 - 0.015:
            use_top = True
            xy = top_xy_cand
        else:
            xy = prism_xy
    else:
        xy = prism_xy

    yaw_list = [float(y) for y in np.linspace(-1.20, 1.20, 121)]
    yaw_list.extend(build_yaw_list_from_pca(xy, 1.22))

    res = fit_l_shape_xy(xy, yaw_list, 1.25)
    if res is None and use_top:
        yaw_list_p = [float(y) for y in np.linspace(-1.20, 1.20, 121)]
        yaw_list_p.extend(build_yaw_list_from_pca(prism_xy, 1.22))
        res = fit_l_shape_xy(prism_xy, yaw_list_p, 1.25)
        xy = prism_xy
        use_top = False
    if res is None:
        return None

    best_score, tx, ty, best_yaw = res

    if use_top and best_score > 3.0e-5:
        yaw_list_p = [float(y) for y in np.linspace(-1.20, 1.20, 121)]
        yaw_list_p.extend(build_yaw_list_from_pca(prism_xy, 1.22))
        res_p = fit_l_shape_xy(prism_xy, yaw_list_p, 1.25)
        if res_p is not None and res_p[0] < best_score * 0.85:
            best_score, tx, ty, best_yaw = res_p
            xy = prism_xy

    if best_score > 4.0e-5:
        full_yaws = [float(y) for y in np.linspace(-math.pi, math.pi, 145)[:-1]]
        full_yaws.extend(build_yaw_list_from_pca(xy, 4.0))
        res_full = fit_l_shape_xy(xy, full_yaws, 4.0)
        if res_full is not None and res_full[0] < best_score * 0.70:
            best_score, tx, ty, best_yaw = res_full

    return np.array([tx, ty, tool_z], dtype=float), norm_angle(best_yaw)


def refine_cube_xyz(robot, cube_res):
    cube_xyz = None
    cube_yaw = 0.0
    approx_xy = None
    if cube_res is not None:
        cand_c = np.array(cube_res[0], dtype=float)
        if cand_c.shape[0] >= 3 and np.all(np.isfinite(cand_c[:3])):
            cube_xyz = cand_c[:3].copy()
            cube_yaw = float(cube_res[1])
            approx_xy = cand_c[:2].copy()

    blue_pts = robot.color_points('blue')
    if blue_pts is not None:
        bpts = np.asarray(blue_pts, dtype=float)
        if bpts.ndim == 2 and bpts.shape[1] >= 3 and len(bpts) >= 5:
            bpts = bpts[np.all(np.isfinite(bpts[:, :3]), axis=1), :3]
            if len(bpts) >= 5:
                tmask = (bpts[:, 2] >= -0.04) & (bpts[:, 2] <= 0.12)
                if int(np.sum(tmask)) >= 5:
                    bpts = bpts[tmask]
                if approx_xy is not None:
                    r = np.linalg.norm(bpts[:, :2] - approx_xy[np.newaxis, :], axis=1)
                    near = bpts[r < 0.12]
                    if len(near) >= 5:
                        bpts = near
                if len(bpts) >= 8:
                    comp = keep_largest_component_2d(bpts[:, :2], 0.02)
                    if int(np.sum(comp)) >= 5:
                        bpts = bpts[comp]
                bz_top = float(np.percentile(bpts[:, 2], 95))
                top_b = bpts[bpts[:, 2] >= bz_top - 0.008]
                if len(top_b) < 6:
                    top_b = bpts[bpts[:, 2] >= bz_top - 0.012]
                if len(top_b) >= 6:
                    x_span = float(np.max(top_b[:, 0]) - np.min(top_b[:, 0]))
                    y_span = float(np.max(top_b[:, 1]) - np.min(top_b[:, 1]))
                    if max(x_span, y_span) >= 0.020:
                        cx = 0.5 * float(np.percentile(top_b[:, 0], 1) + np.percentile(top_b[:, 0], 99))
                        cy = 0.5 * float(np.percentile(top_b[:, 1], 1) + np.percentile(top_b[:, 1], 99))
                        cz = float(np.median(top_b[:, 2])) - 0.02
                        if cz < 0.010 or cz > 0.035:
                            cz = 0.02
                        cube_xyz = np.array([cx, cy, cz], dtype=float)
                        if cube_res is None:
                            cube_yaw = 0.0
                elif cube_xyz is None:
                    cx = float(np.median(bpts[:, 0]))
                    cy = float(np.median(bpts[:, 1]))
                    cz = max(0.015, min(0.03, float(np.percentile(bpts[:, 2], 85)) - 0.02))
                    cube_xyz = np.array([cx, cy, cz], dtype=float)
    return cube_xyz, cube_yaw


def perceive(robot, ctx):
    cube_res = robot.find_color('blue')
    cube_xyz, cube_yaw = refine_cube_xyz(robot, cube_res)
    ctx['cube_xyz'] = cube_xyz
    ctx['cube_yaw'] = cube_yaw

    red_res = robot.find_color('red')
    approx_xy = None
    if red_res is not None:
        cand_r = np.array(red_res[0], dtype=float)
        if np.all(np.isfinite(cand_r[:2])):
            approx_xy = cand_r[:2]

    tool_xyz = None
    tool_yaw = None
    raw_pts = robot.color_points('red')
    if raw_pts is not None:
        pts = np.asarray(raw_pts, dtype=float)
        if pts.ndim == 2 and pts.shape[1] >= 3 and len(pts) >= 10:
            fit = fit_tool_pose(pts[:, :3], approx_xy)
            if fit is not None:
                tool_xyz, tool_yaw = fit

    if tool_xyz is None and red_res is not None:
        r_xyz = np.array(red_res[0], dtype=float)
        r_yaw = norm_angle(float(red_res[1]))
        if r_yaw > math.pi * 0.5:
            r_yaw -= math.pi
        elif r_yaw < -math.pi * 0.5:
            r_yaw += math.pi
        c = math.cos(r_yaw)
        s = math.sin(r_yaw)
        ox = float(r_xyz[0]) - (c * 0.120454545 - s * 0.017045455)
        oy = float(r_xyz[1]) - (s * 0.120454545 + c * 0.017045455)
        tool_xyz = np.array([ox, oy, 0.025], dtype=float)
        tool_yaw = r_yaw

    if tool_xyz is None:
        tool_xyz = np.array([0.0, 0.0, 0.025], dtype=float)
        tool_yaw = 0.0

    ctx['tool_xyz'] = tool_xyz
    ctx['tool_yaw'] = float(tool_yaw)
    ctx['base_xy'] = np.array([-0.615, 0.0], dtype=float)
    ctx['grasp_x_local'] = 0.04


def grasp_tool(robot, ctx):
    tool_xyz = ctx['tool_xyz']
    tool_yaw = float(ctx['tool_yaw'])
    c = math.cos(tool_yaw)
    s = math.sin(tool_yaw)
    z_grasp = float(tool_xyz[2]) + 0.002

    robot.open()
    chosen_gx_local = float(ctx.get('grasp_x_local', 0.04))
    chosen_offset = 0.0
    chosen_gx = float(tool_xyz[0]) + c * chosen_gx_local
    chosen_gy = float(tool_xyz[1]) + s * chosen_gx_local
    chosen_hover = z_grasp + 0.12
    chosen_yaw = tool_yaw
    grasped = False

    gx_candidates = [0.04, 0.05, 0.06, 0.03, 0.07]
    offsets = [0.0, math.pi]
    hover_offsets = [0.12, 0.09]

    for gx_local in gx_candidates:
        gx = float(tool_xyz[0]) + c * gx_local
        gy = float(tool_xyz[1]) + s * gx_local
        for off in offsets:
            gyaw = norm_angle(tool_yaw + off)
            for h_off in hover_offsets:
                z_hover = z_grasp + h_off
                if robot.move([gx, gy, z_hover], gyaw):
                    if robot.move([gx, gy, z_grasp], gyaw) or robot.move([gx, gy, z_grasp + 0.005], gyaw):
                        chosen_gx_local = gx_local
                        chosen_offset = off
                        chosen_gx = gx
                        chosen_gy = gy
                        chosen_hover = z_hover
                        chosen_yaw = gyaw
                        grasped = True
                        break
            if grasped:
                break
        if grasped:
            break

    robot.close()
    robot.move([chosen_gx, chosen_gy, chosen_hover], chosen_yaw)

    ctx['z_grasp'] = z_grasp
    ctx['grip_yaw_offset'] = chosen_offset
    ctx['grasp_x_local'] = chosen_gx_local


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
    delta_candidates = [0.08, 0.0, 0.16, 0.24, -0.08, 0.35, -0.15, -0.25, 0.45, -0.35]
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
            mid_xy = 0.5 * (last_xy + p_xy)
            if float(np.linalg.norm(mid_xy - base_xy)) >= 0.28 and robot.move([float(mid_xy[0]), float(mid_xy[1]), z_hook], yaw_cmd):
                last_xy = mid_xy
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
        new_cube, new_yaw = refine_cube_xyz(robot, check)
        if new_cube is not None and float(np.linalg.norm(new_cube[:2] - base_xy)) >= 0.56:
            ctx['cube_xyz'] = new_cube
            ctx['cube_yaw'] = new_yaw
            if execute_hook(robot, ctx):
                execute_pull(robot, ctx)