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


def keep_largest_component_2d(xy, cell):
    if len(xy) < 20:
        return np.ones(len(xy), dtype=bool)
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
    best_weight = -1
    best_nodes = None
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
        comp = []
        weight = 0
        while len(stack) > 0:
            node = stack.pop()
            comp.append(node)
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
        if weight > best_weight:
            best_weight = weight
            best_nodes = comp

    if best_nodes is None:
        return np.ones(len(xy), dtype=bool)
    keep_node = np.zeros(len(uniq), dtype=bool)
    for node in best_nodes:
        keep_node[node] = True
    return keep_node[inv]


def find_top_z_and_slice(pts):
    z_vals = pts[:, 2]
    z_lo = float(np.min(z_vals))
    z_hi = float(np.max(z_vals))
    if z_hi - z_lo < 0.006:
        z_top = float(np.median(z_vals))
        return z_top, pts

    bin_w = 0.003
    n_bins = max(2, min(80, int(math.ceil((z_hi - z_lo) / bin_w))))
    hist, edges = np.histogram(z_vals, bins=n_bins, range=(z_lo, z_hi))
    peak_max = int(np.max(hist))
    thresh = max(6, int(0.25 * peak_max))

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
        top_pts = pts[(z_vals >= z_top - 0.012) & (z_vals <= z_top + 0.012)]
    else:
        z_top = z_mode
    return z_top, top_pts


def dist_to_l_sq(px, py):
    d1x = np.maximum(np.maximum(0.0 - px, px - 0.2), 0.0)
    d1y = np.maximum(np.maximum(-0.025 - py, py - 0.025), 0.0)
    d1sq = d1x * d1x + d1y * d1y
    d2x = np.maximum(np.maximum(0.15 - px, px - 0.2), 0.0)
    d2y = np.maximum(np.maximum(0.0 - py, py - 0.1), 0.0)
    d2sq = d2x * d2x + d2y * d2y
    return np.minimum(d1sq, d2sq)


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


def refine_pose_centered(cx, cy, yaw, xy_ds, model_xy, cap_sq, w_out, step_xy, step_yaw, n_rounds, cx_loc, cy_loc):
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
    for round_idx in range(n_rounds):
        improved = True
        tries = 0
        while improved and tries < 6:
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


def fit_tool_pose(pts, approx_xy):
    finite = np.all(np.isfinite(pts), axis=1)
    pts = pts[finite]
    if len(pts) < 10:
        return None

    table_mask = (pts[:, 2] >= -0.05) & (pts[:, 2] <= 0.16)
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

    comp_mask = keep_largest_component_2d(pts[:, :2], 0.025)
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
    if tool_z < 0.015 or tool_z > 0.045:
        tool_z = 0.025

    use_top = False
    if len(top_pts) >= 20:
        tx_span = float(np.max(top_pts[:, 0]) - np.min(top_pts[:, 0]))
        ty_span = float(np.max(top_pts[:, 1]) - np.min(top_pts[:, 1]))
        if math.hypot(tx_span, ty_span) >= 0.14:
            use_top = True

    if use_top:
        xy = top_pts[:, :2]
        top_comp = keep_largest_component_2d(xy, 0.025)
        if int(np.sum(top_comp)) >= 15:
            xy = xy[top_comp]
    else:
        prism_pts = pts[(pts[:, 2] >= z_top - 0.052) & (pts[:, 2] <= z_top + 0.012)]
        xy = prism_pts[:, :2] if len(prism_pts) >= 15 else pts[:, :2]

    xy_coarse = voxel_downsample_2d(xy, 0.012)
    xy_coarse = prune_isolated_2d(xy_coarse, 0.028, 3)
    xy_fine = voxel_downsample_2d(xy, 0.006)
    xy_fine = prune_isolated_2d(xy_fine, 0.018, 3)
    if len(xy_fine) > 450:
        xy_fine = voxel_downsample_2d(xy, 0.008)
        xy_fine = prune_isolated_2d(xy_fine, 0.022, 3)
    if len(xy_coarse) < 8 or len(xy_fine) < 8:
        return None

    cx_loc = 0.120454545
    cy_loc = 0.017045455

    model_coarse = make_l_model(11, 4, 4, 9)
    model_fine = make_l_model(18, 6, 6, 15)

    p_mean = np.mean(xy_coarse, axis=0)
    p_med = np.median(xy_coarse, axis=0)
    mx = float(p_mean[0])
    my = float(p_mean[1])
    dx_m = float(p_med[0])
    dy_m = float(p_med[1])

    cap_coarse = 0.032 * 0.032
    cap_mid = 0.024 * 0.024
    cap_fine = 0.014 * 0.014
    cap_tight = 0.009 * 0.009

    all_cands = []
    for yaw in np.linspace(-1.20, 1.20, 97):
        yw = float(yaw)
        c = math.cos(yw)
        s = math.sin(yw)
        rx = c * xy_coarse[:, 0] + s * xy_coarse[:, 1]
        ry = -s * xy_coarse[:, 0] + c * xy_coarse[:, 1]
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
            (0.5 * (x_lo1 + x_hi1) - 0.1, 0.5 * (y_lo1 + y_hi1) - 0.0375),
            (0.5 * (x_lo2 + x_hi2) - 0.1, 0.5 * (y_lo2 + y_hi2) - 0.0375),
            (mean_lx - cx_loc, mean_ly - cy_loc),
            (med_lx - cx_loc, med_ly - cy_loc),
            (x_hi1 - 0.2, y_hi1 - 0.1),
            (x_hi1 - 0.2, y_lo1 + 0.025),
            (x_lo1, y_lo1 + 0.025),
            (x_lo1, y_hi1 - 0.1),
        )
        best_yw_sc = 1e9
        best_yw_lx = 0.0
        best_yw_ly = 0.0
        for lx0, ly0 in loc_candidates:
            sc = score_l_local(rx - lx0, ry - ly0, model_coarse, cap_coarse, 1.4)
            if sc < best_yw_sc:
                best_yw_sc = sc
                best_yw_lx = lx0
                best_yw_ly = ly0
        cx0 = c * (best_yw_lx + cx_loc) - s * (best_yw_ly + cy_loc)
        cy0 = s * (best_yw_lx + cx_loc) + c * (best_yw_ly + cy_loc)
        all_cands.append((best_yw_sc, cx0, cy0, yw))

    all_cands.sort(key=lambda item: item[0])
    seeds = []
    for item in all_cands:
        if len(seeds) == 0:
            seeds.append(item)
            continue
        is_distinct = True
        for prev in seeds:
            if abs(item[3] - prev[3]) < 0.08 and math.hypot(item[1] - prev[1], item[2] - prev[2]) < 0.018:
                is_distinct = False
                break
        if is_distinct:
            seeds.append(item)
        if len(seeds) >= 8:
            break

    refined_mid = []
    for sc0, cx0, cy0, yw0 in seeds:
        sc, rcx, rcy, ryw = refine_pose_centered(
            cx0, cy0, yw0, xy_fine, model_fine, cap_mid, 1.3, 0.009, 0.04, 5, cx_loc, cy_loc
        )
        refined_mid.append((sc, rcx, rcy, ryw))

    refined_mid.sort(key=lambda item: item[0])
    best_score = 1e9
    best_cx = refined_mid[0][1]
    best_cy = refined_mid[0][2]
    best_yaw = refined_mid[0][3]
    for sc0, cx0, cy0, yw0 in refined_mid[:3]:
        sc, rcx, rcy, ryw = refine_pose_centered(
            cx0, cy0, yw0, xy_fine, model_fine, cap_fine, 1.1, 0.004, 0.018, 5, cx_loc, cy_loc
        )
        if sc < best_score:
            best_score = sc
            best_cx = rcx
            best_cy = rcy
            best_yaw = ryw

    sc_t, best_cx, best_cy, best_yaw = refine_pose_centered(
        best_cx, best_cy, best_yaw, xy_fine, model_fine, cap_tight, 1.0, 0.002, 0.008, 4, cx_loc, cy_loc
    )

    best_yaw = norm_angle(best_yaw)
    cb = math.cos(best_yaw)
    sb = math.sin(best_yaw)
    tx = best_cx - (cb * cx_loc - sb * cy_loc)
    ty = best_cy - (sb * cx_loc + cb * cy_loc)
    return np.array([tx, ty, tool_z], dtype=float), best_yaw


def perceive(robot, ctx):
    cube_xyz = None
    cube_yaw = 0.0
    cube_res = robot.find_color('blue')
    if cube_res is not None:
        cand_c = np.array(cube_res[0], dtype=float)
        if np.all(np.isfinite(cand_c)):
            cube_xyz = cand_c
            cube_yaw = float(cube_res[1])

    if cube_xyz is None:
        blue_pts = robot.color_points('blue')
        if blue_pts is not None:
            bpts = np.asarray(blue_pts, dtype=float)
            if bpts.ndim == 2 and bpts.shape[1] >= 3 and len(bpts) >= 5:
                bpts = bpts[np.all(np.isfinite(bpts[:, :3]), axis=1), :3]
                if len(bpts) >= 5:
                    bz = float(np.percentile(bpts[:, 2], 85)) - 0.02
                    cube_xyz = np.array(
                        [float(np.median(bpts[:, 0])), float(np.median(bpts[:, 1])), max(0.02, bz)],
                        dtype=float,
                    )
                    cube_yaw = 0.0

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
    check = robot.find_color('blue')
    if check is not None:
        new_cube = np.array(check[0], dtype=float)
        if float(np.linalg.norm(new_cube[:2] - base_xy)) >= 0.56:
            ctx['cube_xyz'] = new_cube
            if execute_hook(robot, ctx):
                execute_pull(robot, ctx)