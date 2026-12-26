def norm_angle(a):
    return math.atan2(math.sin(a), math.cos(a))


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
    z_lo = float(np.percentile(z_vals, 2))
    z_hi = float(np.percentile(z_vals, 98))
    if z_hi - z_lo < 0.006:
        z_top = float(np.median(z_vals))
        return z_top, pts

    bin_w = 0.0025
    n_bins = max(2, min(80, int(math.ceil((z_hi - z_lo) / bin_w))))
    hist, edges = np.histogram(z_vals, bins=n_bins, range=(z_lo, z_hi))
    peak_max = int(np.max(hist))
    thresh = max(6, int(0.18 * peak_max))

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

    top_pts = pts[(z_vals >= z_mode - 0.010) & (z_vals <= z_mode + 0.012)]
    if len(top_pts) >= 15:
        z_top = float(np.median(top_pts[:, 2]))
        top_pts = pts[(z_vals >= z_top - 0.010) & (z_vals <= z_top + 0.012)]
    else:
        z_top = z_mode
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


def dist_to_l_boundary_sq(px, py):
    y1 = np.clip(py, -0.025, 0.025)
    dsq = px * px + (py - y1) * (py - y1)

    x2 = np.clip(px, 0.0, 0.2)
    d2 = (px - x2) * (px - x2) + (py + 0.025) * (py + 0.025)
    dsq = np.minimum(dsq, d2)

    y3 = np.clip(py, -0.025, 0.1)
    d3 = (px - 0.2) * (px - 0.2) + (py - y3) * (py - y3)
    dsq = np.minimum(dsq, d3)

    x4 = np.clip(px, 0.15, 0.2)
    d4 = (px - x4) * (px - x4) + (py - 0.1) * (py - 0.1)
    dsq = np.minimum(dsq, d4)

    y5 = np.clip(py, 0.025, 0.1)
    d5 = (px - 0.15) * (px - 0.15) + (py - y5) * (py - y5)
    dsq = np.minimum(dsq, d5)

    x6 = np.clip(px, 0.0, 0.15)
    d6 = (px - x6) * (px - x6) + (py - 0.025) * (py - 0.025)
    dsq = np.minimum(dsq, d6)
    return dsq


def closest_points_on_l_boundary(px, py):
    qx = np.zeros_like(px)
    qy = np.clip(py, -0.025, 0.025)
    dsq = (px - qx) * (px - qx) + (py - qy) * (py - qy)

    q2x = np.clip(px, 0.0, 0.2)
    q2y = np.full_like(py, -0.025)
    d2 = (px - q2x) * (px - q2x) + (py - q2y) * (py - q2y)
    m = d2 < dsq
    qx = np.where(m, q2x, qx)
    qy = np.where(m, q2y, qy)
    dsq = np.where(m, d2, dsq)

    q3x = np.full_like(px, 0.2)
    q3y = np.clip(py, -0.025, 0.1)
    d3 = (px - q3x) * (px - q3x) + (py - q3y) * (py - q3y)
    m = d3 < dsq
    qx = np.where(m, q3x, qx)
    qy = np.where(m, q3y, qy)
    dsq = np.where(m, d3, dsq)

    q4x = np.clip(px, 0.15, 0.2)
    q4y = np.full_like(py, 0.1)
    d4 = (px - q4x) * (px - q4x) + (py - q4y) * (py - q4y)
    m = d4 < dsq
    qx = np.where(m, q4x, qx)
    qy = np.where(m, q4y, qy)
    dsq = np.where(m, d4, dsq)

    q5x = np.full_like(px, 0.15)
    q5y = np.clip(py, 0.025, 0.1)
    d5 = (px - q5x) * (px - q5x) + (py - q5y) * (py - q5y)
    m = d5 < dsq
    qx = np.where(m, q5x, qx)
    qy = np.where(m, q5y, qy)
    dsq = np.where(m, d5, dsq)

    q6x = np.clip(px, 0.0, 0.15)
    q6y = np.full_like(py, 0.025)
    d6 = (px - q6x) * (px - q6x) + (py - q6y) * (py - q6y)
    m = d6 < dsq
    qx = np.where(m, q6x, qx)
    qy = np.where(m, q6y, qy)
    dsq = np.where(m, d6, dsq)

    return qx, qy, dsq


def robust_mean(dsq, cap_sq):
    return float(np.mean(dsq / (1.0 + dsq / cap_sq)))


def score_l_combined(cx, cy, yaw, xy_ds, side_xy, model_xy, cap_sq, w_out, w_side, cx_loc, cy_loc):
    c = math.cos(yaw)
    s = math.sin(yaw)
    dx = xy_ds[:, 0] - cx
    dy = xy_ds[:, 1] - cy
    lx = c * dx + s * dy + cx_loc
    ly = -s * dx + c * dy + cy_loc

    d_out_sq = dist_to_l_sq(lx, ly)
    diff_x = model_xy[:, 0:1] - lx[np.newaxis, :]
    diff_y = model_xy[:, 1:2] - ly[np.newaxis, :]
    d_m2p_sq = np.min(diff_x * diff_x + diff_y * diff_y, axis=1)
    sc = w_out * robust_mean(d_out_sq, cap_sq) + robust_mean(d_m2p_sq, cap_sq)

    if w_side > 0.0 and side_xy is not None and len(side_xy) >= 8:
        sdx = side_xy[:, 0] - cx
        sdy = side_xy[:, 1] - cy
        slx = c * sdx + s * sdy + cx_loc
        sly = -s * sdx + c * sdy + cy_loc
        d_side_sq = dist_to_l_boundary_sq(slx, sly)
        sc += w_side * robust_mean(d_side_sq, 0.8 * cap_sq)
    return float(sc)


def refine_pose_combined(cx, cy, yaw, xy_ds, side_xy, model_xy, cap_sq, w_out, w_side, step_xy, step_yaw, n_rounds, cx_loc, cy_loc):
    best_cx = cx
    best_cy = cy
    best_yaw = yaw
    best_score = score_l_combined(best_cx, best_cy, best_yaw, xy_ds, side_xy, model_xy, cap_sq, w_out, w_side, cx_loc, cy_loc)
    dirs = (
        (1, 0, 0), (-1, 0, 0),
        (0, 1, 0), (0, -1, 0),
        (0, 0, 1), (0, 0, -1),
        (1, 1, 0), (1, -1, 0), (-1, 1, 0), (-1, -1, 0),
        (1, 0, 1), (-1, 0, 1), (1, 0, -1), (-1, 0, -1),
        (0, 1, 1), (0, -1, 1), (0, 1, -1), (0, -1, -1),
    )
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
                if abs(nyaw) > 1.25:
                    continue
                sc = score_l_combined(ncx, ncy, nyaw, xy_ds, side_xy, model_xy, cap_sq, w_out, w_side, cx_loc, cy_loc)
                if sc < best_score:
                    best_score = sc
                    best_cx = ncx
                    best_cy = ncy
                    best_yaw = nyaw
                    improved = True
        step_xy *= 0.5
        step_yaw *= 0.5
    return best_score, best_cx, best_cy, best_yaw


def icp_refine_combined(cx, cy, yaw, xy_pts, side_xy, model_xy, cap_sq, w_out, w_side, n_iters, cx_loc, cy_loc):
    c0 = math.cos(yaw)
    s0 = math.sin(yaw)
    cur_tx = float(cx) - (c0 * cx_loc - s0 * cy_loc)
    cur_ty = float(cy) - (s0 * cx_loc + c0 * cy_loc)
    cur_yaw = float(yaw)
    init_score = score_l_combined(cx, cy, yaw, xy_pts, side_xy, model_xy, cap_sq, w_out, w_side, cx_loc, cy_loc)

    if len(xy_pts) < 8:
        return init_score, cx, cy, yaw

    use_side = w_side > 0.0 and side_xy is not None and len(side_xy) >= 8
    inv_n_data = 1.0 / float(len(xy_pts))
    inv_n_mod = 1.0 / float(len(model_xy))
    inv_n_side = (1.0 / float(len(side_xy))) if use_side else 0.0

    for it in range(n_iters):
        frac = float(it) / max(1, n_iters - 1)
        scale = 0.028 * (1.0 - frac) + 0.007 * frac
        scale_sq = scale * scale
        side_scale_sq = 0.8 * scale_sq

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

        src_parts = [np.column_stack((cw_x, cw_y)), np.column_stack((mw_x, mw_y))]
        dst_parts = [xy_pts, xy_pts[nn_idx]]
        wt_parts = [w_data, w_mod]

        if use_side:
            sdx = side_xy[:, 0] - cur_tx
            sdy = side_xy[:, 1] - cur_ty
            slx = c * sdx + s * sdy
            sly = -s * sdx + c * sdy
            sqx_l, sqy_l, d_side_sq = closest_points_on_l_boundary(slx, sly)
            scw_x = cur_tx + c * sqx_l - s * sqy_l
            scw_y = cur_ty + s * sqx_l + c * sqy_l
            w_s = (w_side * inv_n_side) / (1.0 + d_side_sq / side_scale_sq)
            src_parts.append(np.column_stack((scw_x, scw_y)))
            dst_parts.append(side_xy)
            wt_parts.append(w_s)

        src = np.vstack(src_parts)
        dst = np.vstack(dst_parts)
        wt = np.concatenate(wt_parts)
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
        if abs(new_yaw) > 1.25:
            alpha = max(-1.25, min(1.25, new_yaw)) - cur_yaw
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
    icp_score = score_l_combined(icp_cx, icp_cy, cur_yaw, xy_pts, side_xy, model_xy, cap_sq, w_out, w_side, cx_loc, cy_loc)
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
            if abs(item[3] - prev[3]) < yaw_tol and math.hypot(item[1] - prev[1], item[2] - prev[2]) < xy_tol:
                is_distinct = False
                break
        if is_distinct:
            seeds.append(item)
        if len(seeds) >= max_seeds:
            break
    return seeds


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
    if len(top_pts) >= 15:
        tool_z = float(np.median(top_pts[:, 2]) - 0.025)
    else:
        tool_z = float(z_top - 0.025)
    if tool_z < 0.015 or tool_z > 0.038:
        tool_z = 0.025
    z_top_est = tool_z + 0.025
    z_bot_est = tool_z - 0.025

    prism_pts = pts[(pts[:, 2] >= z_bot_est - 0.008) & (pts[:, 2] <= z_top_est + 0.014)]
    if len(prism_pts) < 15:
        prism_pts = pts
    xy = prism_pts[:, :2]

    side_raw = prism_pts[(prism_pts[:, 2] >= z_bot_est + 0.005) & (prism_pts[:, 2] <= z_top_est - 0.011)]
    side_xy = None
    w_side_mid = 0.0
    w_side_fine = 0.0
    w_side_tight = 0.0
    if len(side_raw) >= 16:
        s_ds = voxel_downsample_2d(side_raw[:, :2], 0.0065)
        s_ds = prune_isolated_2d(s_ds, 0.020, 2)
        if len(s_ds) >= 12:
            if len(s_ds) > 260:
                s_ds = voxel_downsample_2d(side_raw[:, :2], 0.009)
            side_xy = s_ds
            w_side_mid = 0.55
            w_side_fine = 0.70
            w_side_tight = 0.80

    xy_coarse = voxel_downsample_2d(xy, 0.011)
    xy_coarse = prune_isolated_2d(xy_coarse, 0.028, 3)
    xy_mid = voxel_downsample_2d(xy, 0.0075)
    xy_mid = prune_isolated_2d(xy_mid, 0.022, 3)
    xy_fine = voxel_downsample_2d(xy, 0.005)
    xy_fine = prune_isolated_2d(xy_fine, 0.018, 3)
    if len(xy_fine) > 480:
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

    yaw_list = [float(y) for y in np.linspace(-1.22, 1.22, 123)]
    centered_c = xy_coarse - p_mean[np.newaxis, :]
    cov = np.dot(centered_c.T, centered_c) / max(1, len(xy_coarse))
    evals, evecs = np.linalg.eigh(cov)
    major = evecs[:, int(np.argmax(evals))]
    pca_yaw = math.atan2(float(major[1]), float(major[0]))
    for k in (-2, -1, 0, 1, 2):
        for off in (-0.25, -0.12, 0.0, 0.12, 0.25):
            cy_cand = norm_angle(pca_yaw + k * 0.5 * math.pi + off)
            if abs(cy_cand) <= 1.23:
                yaw_list.append(cy_cand)

    cap_coarse = 0.048 * 0.048
    cap_coarse_tight = 0.025 * 0.025
    cap_mid = 0.026 * 0.026
    cap_fine = 0.014 * 0.014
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
            sc_w = 1.4 * robust_mean(d_out, cap_coarse) + robust_mean(d_m2p, cap_coarse)
            if sc_w < best_w_sc:
                best_w_sc = sc_w
                best_w_lx = lx0
                best_w_ly = ly0
            sc_t = 1.3 * robust_mean(d_out, cap_coarse_tight) + robust_mean(d_m2p, cap_coarse_tight)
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
    seeds = select_distinct_seeds(cands_wide, 10, 0.06, 0.016)
    extra_seeds = select_distinct_seeds(cands_tight, 6, 0.06, 0.016)
    for item in extra_seeds:
        is_distinct = True
        for prev in seeds:
            if abs(item[3] - prev[3]) < 0.06 and math.hypot(item[1] - prev[1], item[2] - prev[2]) < 0.016:
                is_distinct = False
                break
        if is_distinct:
            seeds.append(item)

    refined_mid = []
    for sc0, cx0, cy0, yw0 in seeds:
        sc, rcx, rcy, ryw = refine_pose_combined(
            cx0, cy0, yw0, xy_mid, side_xy, model_mid, cap_mid, 1.35, w_side_mid, 0.010, 0.04, 5, cx_loc, cy_loc
        )
        refined_mid.append((sc, rcx, rcy, ryw))

    refined_mid.sort(key=lambda item: item[0])
    mid_seeds = select_distinct_seeds(refined_mid, 6, 0.04, 0.012)

    refined_fine = []
    for sc0, cx0, cy0, yw0 in mid_seeds:
        sc_i, icx, icy, iyw = icp_refine_combined(
            cx0, cy0, yw0, xy_fine, side_xy, model_fine, cap_fine, 1.2, w_side_fine, 16, cx_loc, cy_loc
        )
        sc_r, rcx, rcy, ryw = refine_pose_combined(
            icx, icy, iyw, xy_fine, side_xy, model_fine, cap_fine, 1.15, w_side_fine, 0.004, 0.018, 5, cx_loc, cy_loc
        )
        refined_fine.append((sc_r, rcx, rcy, ryw))

    refined_fine.sort(key=lambda item: item[0])
    best_score = 1e9
    best_cx = refined_fine[0][1]
    best_cy = refined_fine[0][2]
    best_yaw = refined_fine[0][3]
    for sc0, cx0, cy0, yw0 in refined_fine[:4]:
        sc_t, rcx, rcy, ryw = icp_refine_combined(
            cx0, cy0, yw0, xy_fine, side_xy, model_fine, cap_tight, 1.0, w_side_tight, 14, cx_loc, cy_loc
        )
        sc_t, rcx, rcy, ryw = refine_pose_combined(
            rcx, rcy, ryw, xy_fine, side_xy, model_fine, cap_tight, 1.0, w_side_tight, 0.002, 0.008, 4, cx_loc, cy_loc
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
    return np.array([tx, ty, tool_z], dtype=float), best_yaw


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
                bz_top = float(np.percentile(bpts[:, 2], 90))
                top_b = bpts[bpts[:, 2] >= bz_top - 0.012]
                if len(top_b) >= 6:
                    x_span = float(np.max(top_b[:, 0]) - np.min(top_b[:, 0]))
                    y_span = float(np.max(top_b[:, 1]) - np.min(top_b[:, 1]))
                    if max(x_span, y_span) >= 0.020:
                        cx = 0.5 * float(np.percentile(top_b[:, 0], 5) + np.percentile(top_b[:, 0], 95))
                        cy = 0.5 * float(np.percentile(top_b[:, 1], 5) + np.percentile(top_b[:, 1], 95))
                        cz = float(np.median(top_b[:, 2])) - 0.02
                        if cz < 0.012 or cz > 0.032:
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
    gx_local = float(ctx.get('grasp_x_local', 0.04))
    c = math.cos(tool_yaw)
    s = math.sin(tool_yaw)
    z_grasp = float(tool_xyz[2]) + 0.002
    z_hover = z_grasp + 0.12

    robot.open()
    grip_offset = 0.0
    grip_yaw = tool_yaw
    used_gx = gx_local
    gx = float(tool_xyz[0]) + c * gx_local
    gy = float(tool_xyz[1]) + s * gx_local
    moved = False

    for gx_try in (gx_local, 0.055, 0.07, 0.03):
        tx = float(tool_xyz[0]) + c * gx_try
        ty = float(tool_xyz[1]) + s * gx_try
        for off in (0.0, math.pi):
            gyaw = norm_angle(tool_yaw + off)
            if robot.move([tx, ty, z_hover], gyaw):
                moved = True
                gx = tx
                gy = ty
                used_gx = gx_try
                grip_offset = off
                grip_yaw = gyaw
                break
        if moved:
            break

    actual_z = z_grasp
    if not robot.move([gx, gy, z_grasp], grip_yaw):
        for z_off in (0.003, 0.006, 0.009):
            if robot.move([gx, gy, z_grasp + z_off], grip_yaw):
                actual_z = z_grasp + z_off
                break
    robot.close()
    cur_z = actual_z
    for z_up in (z_hover, z_grasp + 0.09, z_grasp + 0.06):
        if robot.move([gx, gy, z_up], grip_yaw):
            cur_z = z_up
            break

    ctx['z_grasp'] = actual_z
    ctx['grip_yaw_offset'] = grip_offset
    ctx['grasp_x_local'] = used_gx
    ctx['tcp_xy'] = np.array([gx, gy], dtype=float)
    ctx['tcp_z'] = cur_z
    ctx['tcp_yaw'] = grip_yaw


def move_to_hover(robot, ctx, tcp_x, tcp_y, z_hover, yaw_cmd):
    if robot.move([tcp_x, tcp_y, z_hover], yaw_cmd):
        return True
    if 'tcp_xy' in ctx:
        prev_xy = np.asarray(ctx['tcp_xy'], dtype=float)
        prev_z = float(ctx.get('tcp_z', z_hover))
        mid_x = 0.5 * (float(prev_xy[0]) + tcp_x)
        mid_y = 0.5 * (float(prev_xy[1]) + tcp_y)
        z_hi = max(prev_z, z_hover, z_hover + 0.025)
        if robot.move([mid_x, mid_y, z_hi], yaw_cmd):
            if robot.move([tcp_x, tcp_y, z_hover], yaw_cmd):
                return True
    return False


def descend_to_hook(robot, tcp_x, tcp_y, z_hover, z_hook, yaw_cmd):
    if robot.move([tcp_x, tcp_y, z_hook], yaw_cmd):
        return True
    z_mid = 0.5 * (z_hover + z_hook)
    if robot.move([tcp_x, tcp_y, z_mid], yaw_cmd):
        if robot.move([tcp_x, tcp_y, z_hook], yaw_cmd):
            return True
        robot.move([tcp_x, tcp_y, z_hover], yaw_cmd)
    return False


def execute_hook(robot, ctx, attempt=0):
    base_xy = np.asarray(ctx.get('base_xy', np.array([-0.615, 0.0])), dtype=float)
    cube_xy = np.asarray(ctx['cube_xyz'][:2], dtype=float)
    gx_local = float(ctx.get('grasp_x_local', 0.04))
    z_grasp = float(ctx.get('z_grasp', 0.027))
    grip_offset = float(ctx.get('grip_yaw_offset', 0.0))

    vec = cube_xy - base_xy
    phi_radial = math.atan2(float(vec[1]), float(vec[0]))
    hover_levels = [z_grasp + 0.105, z_grasp + 0.08]

    if attempt == 0:
        z_hooks = [z_grasp + 0.008]
        delta_candidates = [0.12, 0.08, 0.18, 0.24, 0.0, -0.08, 0.35, -0.15, 0.45, -0.25]
        pocket_candidates = [
            (0.108, 0.065),
            (0.112, 0.063),
            (0.116, 0.062),
            (0.104, 0.068),
            (0.120, 0.062),
            (0.112, 0.058),
        ]
    elif attempt == 1:
        z_hooks = [z_grasp + 0.005, z_grasp + 0.008]
        delta_candidates = [0.18, 0.24, 0.10, 0.0, 0.32, -0.08, 0.42, -0.20, 0.55]
        pocket_candidates = [
            (0.112, 0.062),
            (0.105, 0.066),
            (0.118, 0.060),
            (0.110, 0.056),
            (0.102, 0.070),
        ]
    elif attempt == 2:
        z_hooks = [z_grasp + 0.007, z_grasp + 0.011]
        delta_candidates = [0.14, 0.22, 0.04, 0.30, -0.06, -0.16, 0.40, -0.28, 0.52, -0.38]
        pocket_candidates = [
            (0.102, 0.068),
            (0.110, 0.064),
            (0.116, 0.064),
            (0.122, 0.062),
            (0.108, 0.058),
        ]
    else:
        z_hooks = [z_grasp + 0.008, z_grasp + 0.004, z_grasp + 0.012]
        delta_candidates = [0.15, 0.25, 0.05, -0.05, 0.35, -0.15, 0.45, -0.25, 0.60, -0.40]
        pocket_candidates = [
            (0.108, 0.065),
            (0.114, 0.062),
            (0.120, 0.060),
            (0.100, 0.070),
            (0.112, 0.055),
        ]

    for z_hook in z_hooks:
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
                    if move_to_hover(robot, ctx, tcp_x, tcp_y, z_hover, yaw_cmd):
                        if descend_to_hook(robot, tcp_x, tcp_y, z_hover, z_hook, yaw_cmd):
                            ctx['hook_tcp_xy'] = np.array([tcp_x, tcp_y], dtype=float)
                            ctx['hook_phi'] = phi
                            ctx['hook_yaw_cmd'] = yaw_cmd
                            ctx['hook_z'] = z_hook
                            ctx['hook_lx_c'] = lx_c
                            ctx['hook_ly_c'] = ly_c
                            ctx['tcp_xy'] = np.array([tcp_x, tcp_y], dtype=float)
                            ctx['tcp_z'] = z_hook
                            ctx['tcp_yaw'] = yaw_cmd
                            return True
                        ctx['tcp_xy'] = np.array([tcp_x, tcp_y], dtype=float)
                        ctx['tcp_z'] = z_hover
                        ctx['tcp_yaw'] = yaw_cmd
    return False


def hook(robot, ctx):
    execute_hook(robot, ctx, attempt=0)


def execute_pull(robot, ctx):
    base_xy = np.asarray(ctx.get('base_xy', np.array([-0.615, 0.0])), dtype=float)
    cube_xy = np.asarray(ctx['cube_xyz'][:2], dtype=float)
    tcp_start = np.asarray(ctx['hook_tcp_xy'], dtype=float)
    phi = float(ctx['hook_phi'])
    yaw_cmd = float(ctx['hook_yaw_cmd'])
    z_hook = float(ctx['hook_z'])
    lx_c = float(ctx.get('hook_lx_c', 0.108))

    to_base = base_xy - cube_xy
    dist = float(np.linalg.norm(to_base))
    if dist < 1e-6:
        return 0.0
    u_radial = to_base / dist

    c = math.cos(phi)
    s = math.sin(phi)
    u_loc_x = c * float(u_radial[0]) + s * float(u_radial[1])
    u_loc_y = -s * float(u_radial[0]) + c * float(u_radial[1])

    if u_loc_y >= 0.10 and u_loc_x <= -0.50:
        u_pull = u_radial
    else:
        alpha = 0.12
        plx = -math.cos(alpha)
        ply = math.sin(alpha)
        u_pull = np.array([c * plx - s * ply, s * plx + c * ply], dtype=float)

    cos_rad = max(0.5, float(np.dot(u_pull, u_radial)))
    gap = max(0.0, (0.15 - lx_c) - 0.02)
    r_target = 0.45
    pull_dist = max(0.0, (dist - r_target) / cos_rad + gap)
    pull_dist = min(pull_dist, 0.58)

    n_steps = max(1, int(math.ceil(pull_dist / 0.035)))
    last_xy = tcp_start.copy()
    cur_z = z_hook
    z_max_pull = z_hook + 0.008

    for step_idx in range(1, n_steps + 1):
        frac = float(step_idx) / n_steps
        p_xy = tcp_start + u_pull * (pull_dist * frac)
        if float(np.linalg.norm(p_xy - base_xy)) < 0.27:
            break
        if robot.move([float(p_xy[0]), float(p_xy[1]), cur_z], yaw_cmd):
            last_xy = p_xy
            continue
        mid_xy = 0.5 * (last_xy + p_xy)
        if robot.move([float(mid_xy[0]), float(mid_xy[1]), cur_z], yaw_cmd):
            last_xy = mid_xy
            if robot.move([float(p_xy[0]), float(p_xy[1]), cur_z], yaw_cmd):
                last_xy = p_xy
                continue
        if cur_z + 0.004 <= z_max_pull:
            z_try = cur_z + 0.004
            if robot.move([float(p_xy[0]), float(p_xy[1]), z_try], yaw_cmd):
                cur_z = z_try
                last_xy = p_xy
                continue
            if robot.move([float(mid_xy[0]), float(mid_xy[1]), z_try], yaw_cmd):
                cur_z = z_try
                last_xy = mid_xy
                continue
        rad_xy = last_xy + u_radial * 0.02
        if float(np.linalg.norm(rad_xy - base_xy)) >= 0.27:
            if robot.move([float(rad_xy[0]), float(rad_xy[1]), cur_z], yaw_cmd):
                last_xy = rad_xy
                continue
        break

    lift_z = cur_z
    for z_off in (0.10, 0.075, 0.05):
        if robot.move([float(last_xy[0]), float(last_xy[1]), cur_z + z_off], yaw_cmd):
            lift_z = cur_z + z_off
            break

    ctx['tcp_xy'] = last_xy.copy()
    ctx['tcp_z'] = lift_z
    ctx['tcp_yaw'] = yaw_cmd
    return float(np.linalg.norm(last_xy - tcp_start))


def pull(robot, ctx):
    if 'hook_tcp_xy' not in ctx:
        if not execute_hook(robot, ctx, attempt=0):
            return
    pulled = execute_pull(robot, ctx)
    base_xy = np.asarray(ctx.get('base_xy', np.array([-0.615, 0.0])), dtype=float)
    miss_attempt = 0

    for retry_idx in range(3):
        check = robot.find_color('blue')
        if check is None:
            break
        new_cube, new_yaw = refine_cube_xyz(robot, check)
        if new_cube is None:
            break
        new_dist = float(np.linalg.norm(new_cube[:2] - base_xy))
        if new_dist < 0.56:
            ctx['cube_xyz'] = new_cube
            ctx['cube_yaw'] = new_yaw
            break

        prev_xy = np.asarray(ctx['cube_xyz'][:2], dtype=float)
        cube_moved = float(np.linalg.norm(new_cube[:2] - prev_xy))
        ctx['cube_xyz'] = new_cube
        ctx['cube_yaw'] = new_yaw

        if cube_moved < 0.04 or pulled < 0.04:
            miss_attempt = min(3, miss_attempt + 1)
        if execute_hook(robot, ctx, attempt=miss_attempt):
            pulled = execute_pull(robot, ctx)
        else:
            if miss_attempt < 3:
                miss_attempt += 1
                if execute_hook(robot, ctx, attempt=miss_attempt):
                    pulled = execute_pull(robot, ctx)
                    continue
            break