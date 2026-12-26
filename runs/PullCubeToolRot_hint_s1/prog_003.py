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


def largest_component_2d(pts, cell):
    if len(pts) < 10:
        return pts
    min_x = float(np.min(pts[:, 0]))
    min_y = float(np.min(pts[:, 1]))
    ix = np.floor((pts[:, 0] - min_x) / cell).astype(np.int64)
    iy = np.floor((pts[:, 1] - min_y) / cell).astype(np.int64)
    stride = int(np.max(iy)) + 10
    keys = ix * stride + iy
    uniq, inv, cnt = np.unique(keys, return_inverse=True, return_counts=True)
    ux = uniq // stride
    uy = uniq - ux * stride
    key_to_u = {}
    for u_idx in range(len(uniq)):
        key_to_u[(int(ux[u_idx]), int(uy[u_idx]))] = u_idx
    visited = set()
    best_cells = []
    best_count = -1
    for u_idx in range(len(uniq)):
        uk = (int(ux[u_idx]), int(uy[u_idx]))
        if uk in visited:
            continue
        stack = [uk]
        visited.add(uk)
        comp_cells = []
        comp_count = 0
        while stack:
            cx, cy = stack.pop()
            ci = key_to_u[(cx, cy)]
            comp_cells.append(ci)
            comp_count += int(cnt[ci])
            for dx in (-1, 0, 1):
                for dy in (-1, 0, 1):
                    if dx == 0 and dy == 0:
                        continue
                    nk = (cx + dx, cy + dy)
                    if nk in key_to_u and nk not in visited:
                        visited.add(nk)
                        stack.append(nk)
        if comp_count > best_count:
            best_count = comp_count
            best_cells = comp_cells
    if best_count >= 10:
        mask = np.zeros(len(uniq), dtype=bool)
        mask[np.array(best_cells, dtype=np.int64)] = True
        return pts[mask[inv]]
    return pts


def dist_to_l_sq(px, py):
    d1x = np.maximum(np.maximum(0.0 - px, px - 0.2), 0.0)
    d1y = np.maximum(np.maximum(-0.025 - py, py - 0.025), 0.0)
    d1sq = d1x * d1x + d1y * d1y
    d2x = np.maximum(np.maximum(0.15 - px, px - 0.2), 0.0)
    d2y = np.maximum(np.maximum(0.0 - py, py - 0.1), 0.0)
    d2sq = d2x * d2x + d2y * d2y
    return np.minimum(d1sq, d2sq)


def origin_from_centroid(cx, cy, yaw):
    c = math.cos(yaw)
    s = math.sin(yaw)
    tx = cx - (c * 0.1204545 - s * 0.0170455)
    ty = cy - (s * 0.1204545 + c * 0.0170455)
    return tx, ty


def centroid_from_origin(tx, ty, yaw):
    c = math.cos(yaw)
    s = math.sin(yaw)
    cx = tx + (c * 0.1204545 - s * 0.0170455)
    cy = ty + (s * 0.1204545 + c * 0.0170455)
    return cx, cy


def estimate_top_z(zs):
    z_hi = float(np.percentile(zs, 95))
    z_max_rob = float(np.percentile(zs, 99))
    z_lo = float(np.percentile(zs, 2))
    if z_hi - z_lo > 0.010:
        z_win_lo = max(z_lo, z_hi - 0.030)
        z_win_hi = max(z_max_rob, z_hi + 0.008)
        if z_win_hi > z_win_lo + 0.004:
            n_bins = max(4, int(math.ceil((z_win_hi - z_win_lo) / 0.002)))
            hist, edges = np.histogram(zs, bins=n_bins, range=(z_win_lo, z_win_hi))
            peak_idx = int(np.argmax(hist))
            z_peak = 0.5 * (float(edges[peak_idx]) + float(edges[peak_idx + 1]))
            z_band = zs[np.abs(zs - z_peak) <= 0.008]
            if len(z_band) >= 10:
                return float(np.median(z_band))
            return z_peak
    return float(np.median(zs))


def score_l_pose(tx, ty, yaw, xy_ds, model_xy, cap_dist):
    c = math.cos(yaw)
    s = math.sin(yaw)
    dx = xy_ds[:, 0] - tx
    dy = xy_ds[:, 1] - ty
    lx = c * dx + s * dy
    ly = -s * dx + c * dy
    cap_sq = cap_dist * cap_dist
    d_out = np.sqrt(np.minimum(dist_to_l_sq(lx, ly), cap_sq))
    diff_x = model_xy[:, 0:1] - lx[np.newaxis, :]
    diff_y = model_xy[:, 1:2] - ly[np.newaxis, :]
    d_m2p = np.sqrt(np.minimum(np.min(diff_x * diff_x + diff_y * diff_y, axis=1), cap_sq))
    return float(1.15 * np.mean(d_out) + 0.85 * np.mean(d_m2p))


def refine_centroid_pose(cx, cy, yaw, xy_ds, model_xy, cap_dist, step_xy, step_yaw, rounds):
    tx, ty = origin_from_centroid(cx, cy, yaw)
    best_sc = score_l_pose(tx, ty, yaw, xy_ds, model_xy, cap_dist)
    best_cx = cx
    best_cy = cy
    best_yaw = yaw
    for round_idx in range(rounds):
        improved = True
        tries = 0
        while improved and tries < 5:
            improved = False
            tries += 1
            cur_yaw = best_yaw
            for dyaw in (-step_yaw, step_yaw):
                cand_yaw = norm_angle(cur_yaw + dyaw)
                ctx_x, ctx_y = origin_from_centroid(best_cx, best_cy, cand_yaw)
                sc = score_l_pose(ctx_x, ctx_y, cand_yaw, xy_ds, model_xy, cap_dist)
                if sc < best_sc:
                    best_sc = sc
                    best_yaw = cand_yaw
                    improved = True
            cur_cx = best_cx
            cur_cy = best_cy
            for dx in (-step_xy, 0.0, step_xy):
                for dy in (-step_xy, 0.0, step_xy):
                    if dx == 0.0 and dy == 0.0:
                        continue
                    cand_cx = cur_cx + dx
                    cand_cy = cur_cy + dy
                    ctx_x, ctx_y = origin_from_centroid(cand_cx, cand_cy, best_yaw)
                    sc = score_l_pose(ctx_x, ctx_y, best_yaw, xy_ds, model_xy, cap_dist)
                    if sc < best_sc:
                        best_sc = sc
                        best_cx = cand_cx
                        best_cy = cand_cy
                        improved = True
        step_xy *= 0.5
        step_yaw *= 0.5
    return best_sc, best_cx, best_cy, norm_angle(best_yaw)


def eval_angle_seed(yw, xy_coarse, model_coarse, cx_mean, cy_mean, cx_med, cy_med):
    c = math.cos(yw)
    s = math.sin(yw)
    rx = c * xy_coarse[:, 0] + s * xy_coarse[:, 1]
    ry = -s * xy_coarse[:, 0] + c * xy_coarse[:, 1]
    x_lo = float(np.percentile(rx, 1))
    x_hi = float(np.percentile(rx, 99))
    y_lo = float(np.percentile(ry, 1))
    y_hi = float(np.percentile(ry, 99))
    x_mid = 0.5 * (x_lo + x_hi) - 0.1
    y_mid = 0.5 * (y_lo + y_hi) - 0.0375
    loc_candidates = [
        (x_mid, y_mid),
        (c * cx_mean + s * cy_mean - 0.1204545, -s * cx_mean + c * cy_mean - 0.0170455),
        (c * cx_med + s * cy_med - 0.1204545, -s * cx_med + c * cy_med - 0.0170455),
        (x_hi - 0.2, y_hi - 0.1),
        (x_hi - 0.2, y_lo + 0.025),
        (x_lo, y_lo + 0.025),
        (x_lo, y_mid),
        (x_hi - 0.2, y_mid),
    ]
    best_a_sc = 1e9
    best_a_tx = cx_mean
    best_a_ty = cy_mean
    for lx0, ly0 in loc_candidates:
        tx = c * lx0 - s * ly0
        ty = s * lx0 + c * ly0
        sc = score_l_pose(tx, ty, yw, xy_coarse, model_coarse, 0.06)
        if sc < best_a_sc:
            best_a_sc = sc
            best_a_tx = tx
            best_a_ty = ty
    cand_cx, cand_cy = centroid_from_origin(best_a_tx, best_a_ty, yw)
    return best_a_sc, cand_cx, cand_cy, yw


def pick_diverse_seeds(items, max_n, min_sep):
    items_sorted = sorted(items, key=lambda item: item[0])
    seeds = []
    for item in items_sorted:
        yw = item[3]
        far = True
        for prev in seeds:
            if abs(norm_angle(yw - prev[3])) < min_sep:
                far = False
                break
        if far:
            seeds.append(item)
            if len(seeds) >= max_n:
                break
    return seeds


def fit_tool_pose(pts, expected_tool_z):
    finite = np.all(np.isfinite(pts), axis=1)
    pts = pts[finite]
    if len(pts) < 6:
        return None
    med_xy = np.median(pts[:, :2], axis=0)
    r_xy = np.linalg.norm(pts[:, :2] - med_xy, axis=1)
    pts_rad = pts[r_xy < 0.5]
    if len(pts_rad) >= 6:
        pts = pts_rad
    med_z = float(np.median(pts[:, 2]))
    pts_z = pts[np.abs(pts[:, 2] - med_z) < 0.08]
    if len(pts_z) >= 6:
        pts = pts_z
    if len(pts) >= 10:
        pts = largest_component_2d(pts, 0.025)
    if len(pts) < 6:
        return None

    z_top_ref = estimate_top_z(pts[:, 2])
    tool_z = z_top_ref - 0.025
    if expected_tool_z is not None and abs(tool_z - expected_tool_z) > 0.025:
        tool_z = expected_tool_z
        z_top_ref = expected_tool_z + 0.025

    top_pts = pts[np.abs(pts[:, 2] - z_top_ref) <= 0.014]
    span_all = float(math.hypot(float(np.max(pts[:, 0]) - np.min(pts[:, 0])),
                                float(np.max(pts[:, 1]) - np.min(pts[:, 1]))))
    if len(top_pts) >= 40:
        span_top = float(math.hypot(float(np.max(top_pts[:, 0]) - np.min(top_pts[:, 0])),
                                    float(np.max(top_pts[:, 1]) - np.min(top_pts[:, 1]))))
    else:
        span_top = 0.0

    if len(top_pts) >= 40 and span_top >= 0.175 and span_top >= 0.90 * span_all:
        use_pts = top_pts
    else:
        use_pts = pts[(pts[:, 2] >= z_top_ref - 0.044) & (pts[:, 2] <= z_top_ref + 0.014)]
        if len(use_pts) < 12:
            use_pts = pts
    xy = use_pts[:, :2]

    xy_coarse = voxel_downsample_2d(xy, 0.012)
    xy_fine = voxel_downsample_2d(xy, 0.007)
    xy_polish = voxel_downsample_2d(xy, 0.005)
    if len(xy_coarse) < 15:
        xy_coarse = xy
    if len(xy_fine) < 20:
        xy_fine = xy
    if len(xy_polish) < 25:
        xy_polish = xy_fine

    model_coarse = make_l_model(10, 4, 4, 8)
    model_fine = make_l_model(15, 5, 5, 12)
    model_polish = make_l_model(20, 6, 6, 15)

    cx_mean = float(np.mean(xy_coarse[:, 0]))
    cy_mean = float(np.mean(xy_coarse[:, 1]))
    cx_med = float(np.median(xy_coarse[:, 0]))
    cy_med = float(np.median(xy_coarse[:, 1]))

    dx_c = xy_coarse[:, 0] - cx_mean
    dy_c = xy_coarse[:, 1] - cy_mean
    cov_xx = float(np.mean(dx_c * dx_c))
    cov_yy = float(np.mean(dy_c * dy_c))
    cov_xy = float(np.mean(dx_c * dy_c))
    pca_angle = 0.5 * math.atan2(2.0 * cov_xy, cov_xx - cov_yy)

    in_limit = math.radians(75.0)
    in_yaws = [float(a) for a in np.linspace(-in_limit, in_limit, 51)]
    out_yaws = [float(a) for a in np.linspace(-math.pi, math.pi, 61)[:-1] if abs(a) > in_limit]
    pca_yaws = [norm_angle(pca_angle - 0.3158), norm_angle(pca_angle + math.pi - 0.3158)]
    for py in pca_yaws:
        if abs(py) <= in_limit:
            in_yaws.append(py)
        else:
            out_yaws.append(py)

    in_results = [eval_angle_seed(yw, xy_coarse, model_coarse, cx_mean, cy_mean, cx_med, cy_med) for yw in in_yaws]
    out_results = [eval_angle_seed(yw, xy_coarse, model_coarse, cx_mean, cy_mean, cx_med, cy_med) for yw in out_yaws]

    in_seeds = pick_diverse_seeds(in_results, 5, 0.22)
    out_seeds = pick_diverse_seeds(out_results, 3, 0.25)

    best_in = (1e9, cx_mean, cy_mean, 0.0)
    for sc0, cx0, cy0, yw0 in in_seeds:
        cand = refine_centroid_pose(cx0, cy0, yw0, xy_fine, model_fine, 0.03, 0.010, 0.06, 5)
        if cand[0] < best_in[0]:
            best_in = cand

    best_out = (1e9, cx_mean, cy_mean, 0.0)
    for sc0, cx0, cy0, yw0 in out_seeds:
        cand = refine_centroid_pose(cx0, cy0, yw0, xy_fine, model_fine, 0.03, 0.010, 0.06, 5)
        if cand[0] < best_out[0]:
            best_out = cand

    if best_out[0] < 0.72 * best_in[0]:
        chosen = best_out
    else:
        chosen = best_in

    best_sc, best_cx, best_cy, best_yaw = refine_centroid_pose(
        chosen[1], chosen[2], chosen[3], xy_polish, model_polish, 0.02, 0.004, 0.025, 5
    )
    best_tx, best_ty = origin_from_centroid(best_cx, best_cy, best_yaw)
    return np.array([best_tx, best_ty, tool_z], dtype=float), norm_angle(best_yaw)


def perceive(robot, ctx):
    expected_tool_z = None
    cube_res = robot.find_color('blue')
    if cube_res is not None:
        cube_xyz = np.array(cube_res[0], dtype=float)
        ctx['cube_xyz'] = cube_xyz
        ctx['cube_yaw'] = float(cube_res[1])
        expected_tool_z = float(cube_xyz[2]) + 0.005

    tool_xyz = None
    tool_yaw = 0.0
    raw_pts = robot.color_points('red')
    if raw_pts is not None:
        pts = np.asarray(raw_pts, dtype=float)
        if pts.ndim == 2 and pts.shape[1] >= 3 and len(pts) >= 6:
            fit = fit_tool_pose(pts[:, :3], expected_tool_z)
            if fit is not None:
                tool_xyz, tool_yaw = fit

    if tool_xyz is None:
        red_res = robot.find_color('red')
        if red_res is not None:
            r_xyz = np.array(red_res[0], dtype=float)
            r_yaw = norm_angle(float(red_res[1]))
            ox, oy = origin_from_centroid(float(r_xyz[0]), float(r_xyz[1]), r_yaw)
            z_est = expected_tool_z if expected_tool_z is not None else 0.025
            tool_xyz = np.array([ox, oy, z_est], dtype=float)
            tool_yaw = r_yaw

    if tool_xyz is not None:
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