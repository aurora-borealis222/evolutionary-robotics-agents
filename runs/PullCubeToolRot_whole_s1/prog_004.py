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


def refine_l_pose(init_tx, init_ty, init_yaw, xy_fine, model_fine):
    best_tx = init_tx
    best_ty = init_ty
    best_yaw = init_yaw
    best_score = score_l_pose(best_tx, best_ty, best_yaw, xy_fine, model_fine)
    step_xy = 0.008
    step_yaw = 0.05
    for round_idx in range(8):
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
                        if dx == 0.0 and dy == 0.0 and dyaw == 0.0:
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
    return best_score, best_tx, best_ty, best_yaw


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
    top_pts = pts[np.abs(pts[:, 2] - z_top) <= 0.015]
    if len(top_pts) >= 20:
        use_pts = top_pts
    else:
        use_pts = pts
    tool_z = float(np.median(use_pts[:, 2]) - 0.025)
    tool_z = float(np.clip(tool_z, 0.018, 0.035))
    xy = use_pts[:, :2]
    xy_coarse = voxel_downsample_2d(xy, 0.008)
    xy_fine = voxel_downsample_2d(xy, 0.006)
    model_coarse = make_l_model(15, 5, 5, 12)
    model_fine = make_l_model(17, 6, 6, 15)

    cx_mean = float(np.mean(xy_coarse[:, 0]))
    cy_mean = float(np.mean(xy_coarse[:, 1]))
    coarse_results = []

    for yaw in np.linspace(-1.35, 1.35, 55):
        yw = float(yaw)
        c = math.cos(yw)
        s = math.sin(yw)
        rx = c * xy_coarse[:, 0] + s * xy_coarse[:, 1]
        ry = -s * xy_coarse[:, 0] + c * xy_coarse[:, 1]
        x_lo = float(np.percentile(rx, 1))
        x_hi = float(np.percentile(rx, 99))
        y_lo = float(np.percentile(ry, 1))
        y_hi = float(np.percentile(ry, 99))
        loc_candidates = [
            (0.5 * (x_lo + x_hi) - 0.1, 0.5 * (y_lo + y_hi) - 0.0375),
            (c * cx_mean + s * cy_mean - 0.12045, -s * cx_mean + c * cy_mean - 0.01705),
        ]
        for lx0, ly0 in loc_candidates:
            tx = c * lx0 - s * ly0
            ty = s * lx0 + c * ly0
            sc = score_l_pose(tx, ty, yw, xy_coarse, model_coarse)
            coarse_results.append((sc, tx, ty, yw))

    coarse_results.sort(key=lambda item: item[0])
    chosen = []
    for item in coarse_results:
        sc, tx, ty, yw = item
        is_distinct = True
        for prev in chosen:
            if abs(norm_angle(yw - prev[3])) < 0.15 and math.hypot(tx - prev[1], ty - prev[2]) < 0.03:
                is_distinct = False
                break
        if is_distinct:
            chosen.append(item)
        if len(chosen) >= 3:
            break

    best_score = 1e9
    best_tx = cx_mean - 0.12045
    best_ty = cy_mean - 0.01705
    best_yaw = 0.0
    for sc0, tx0, ty0, yw0 in chosen:
        sc, tx, ty, yw = refine_l_pose(tx0, ty0, yw0, xy_fine, model_fine)
        if sc < best_score:
            best_score = sc
            best_tx = tx
            best_ty = ty
            best_yaw = yw

    return np.array([best_tx, best_ty, tool_z], dtype=float), norm_angle(best_yaw)


def perceive(robot, ctx):
    cube_res = robot.find_color('blue')
    if cube_res is not None:
        ctx['cube_xyz'] = np.array(cube_res[0], dtype=float)
        ctx['cube_yaw'] = float(cube_res[1])

    tool_xyz = None
    tool_yaw = None
    used_pc = False
    raw_pts = robot.color_points('red')
    if raw_pts is not None:
        pts = np.asarray(raw_pts, dtype=float)
        if pts.ndim == 2 and pts.shape[1] >= 3 and len(pts) >= 10:
            fit = fit_tool_pose(pts[:, :3])
            if fit is not None:
                tool_xyz, tool_yaw = fit
                used_pc = True

    if tool_xyz is None:
        red_res = robot.find_color('red')
        if red_res is not None:
            r_xyz = np.array(red_res[0], dtype=float)
            r_yaw = norm_angle(float(red_res[1]))
            c = math.cos(r_yaw)
            s = math.sin(r_yaw)
            ox = float(r_xyz[0]) - (c * 0.12045 - s * 0.01705)
            oy = float(r_xyz[1]) - (s * 0.12045 + c * 0.01705)
            tool_xyz = np.array([ox, oy, 0.025], dtype=float)
            tool_yaw = r_yaw

    ctx['tool_xyz'] = tool_xyz
    ctx['tool_yaw'] = float(tool_yaw)
    ctx['base_xy'] = np.array([-0.615, 0.0], dtype=float)
    ctx['grasp_x_local'] = 0.032 if used_pc else 0.04


def grasp_tool(robot, ctx):
    tool_xyz = ctx['tool_xyz']
    tool_yaw = float(ctx['tool_yaw'])
    pref_gx = float(ctx.get('grasp_x_local', 0.032))
    c = math.cos(tool_yaw)
    s = math.sin(tool_yaw)
    z_grasp = float(tool_xyz[2]) + 0.002
    z_hover = z_grasp + 0.12

    robot.open()
    gx_candidates = [pref_gx, 0.04, 0.055, 0.07]
    chosen_gx = pref_gx
    chosen_gy = float(tool_xyz[1]) + s * pref_gx
    chosen_wx = float(tool_xyz[0]) + c * pref_gx
    chosen_offset = 0.0
    chosen_yaw = tool_yaw
    grasped = False

    for gx_local in gx_candidates:
        gx = float(tool_xyz[0]) + c * gx_local
        gy = float(tool_xyz[1]) + s * gx_local
        for grip_offset in (0.0, math.pi):
            grip_yaw = norm_angle(tool_yaw + grip_offset)
            if not robot.move([gx, gy, z_hover], grip_yaw):
                continue
            grasp_ok = robot.move([gx, gy, z_grasp], grip_yaw)
            if not grasp_ok:
                grasp_ok = robot.move([gx, gy, z_grasp + 0.005], grip_yaw)
            if grasp_ok:
                chosen_gx = gx_local
                chosen_wx = gx
                chosen_gy = gy
                chosen_offset = grip_offset
                chosen_yaw = grip_yaw
                grasped = True
                break
        if grasped:
            break

    robot.close()
    robot.move([chosen_wx, chosen_gy, z_hover], chosen_yaw)

    ctx['z_grasp'] = z_grasp
    ctx['grip_yaw_offset'] = chosen_offset
    ctx['grasp_x_local'] = chosen_gx


def cube_clear_of_tool(lx_c, ly_c, cube_yaw, phi, margin):
    if cube_yaw is None:
        half_ext = 0.0283
    else:
        theta = float(cube_yaw) - phi
        half_ext = 0.02 * (abs(math.cos(theta)) + abs(math.sin(theta)))
    if lx_c + half_ext + margin >= 0.15:
        return False
    if ly_c - half_ext - margin <= 0.025:
        return False
    if ly_c >= 0.085:
        return False
    return True


def execute_hook(robot, ctx):
    base_xy = np.asarray(ctx.get('base_xy', np.array([-0.615, 0.0])), dtype=float)
    cube_xy = np.asarray(ctx['cube_xyz'][:2], dtype=float)
    cube_yaw = ctx.get('cube_yaw', None)
    gx_local = float(ctx.get('grasp_x_local', 0.032))
    z_grasp = float(ctx.get('z_grasp', 0.027))
    grip_offset = float(ctx.get('grip_yaw_offset', 0.0))

    vec = cube_xy - base_xy
    phi_radial = math.atan2(float(vec[1]), float(vec[0]))
    hover_levels = [z_grasp + 0.10, z_grasp + 0.078]

    deltas_bal = [0.08, 0.04, 0.0, -0.12, -0.24, -0.36, -0.50, 0.16, 0.24]
    deltas_reach = [-0.36, -0.50, -0.24, -0.12, -0.62, 0.08, 0.0, 0.16]

    tiers = [
        (0.100, 0.066, deltas_bal, 0.005, z_grasp + 0.008),
        (0.106, 0.066, deltas_bal, 0.004, z_grasp + 0.008),
        (0.112, 0.066, deltas_reach, 0.003, z_grasp + 0.008),
        (0.118, 0.066, deltas_reach, 0.002, z_grasp + 0.008),
        (0.110, 0.068, deltas_reach, 0.002, z_grasp + 0.012),
        (0.118, 0.064, deltas_reach, 0.001, z_grasp + 0.013),
        (0.122, 0.064, deltas_reach, 0.000, z_grasp + 0.013),
    ]

    for lx_c, ly_c, delta_list, margin, z_hook in tiers:
        rx_off = lx_c - gx_local
        ry_off = ly_c
        for delta in delta_list:
            phi = norm_angle(phi_radial + delta)
            if not cube_clear_of_tool(lx_c, ly_c, cube_yaw, phi, margin):
                continue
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
                        ctx['hook_ly_c'] = ly_c
                        return True
    return False


def hook(robot, ctx):
    execute_hook(robot, ctx)


def move_pull_segment(robot, start_xy, u_dir, seg_dist, z_hook, yaw_cmd, base_xy):
    if seg_dist <= 1e-4:
        return start_xy.copy(), True
    n_steps = max(1, int(math.ceil(seg_dist / 0.04)))
    last_xy = start_xy.copy()
    for step_idx in range(1, n_steps + 1):
        frac = float(step_idx) / n_steps
        p_xy = start_xy + u_dir * (seg_dist * frac)
        if float(np.linalg.norm(p_xy - base_xy)) < 0.28:
            return last_xy, False
        if robot.move([float(p_xy[0]), float(p_xy[1]), z_hook], yaw_cmd):
            last_xy = p_xy
        else:
            mid_xy = 0.5 * (last_xy + p_xy)
            if float(np.linalg.norm(mid_xy - base_xy)) >= 0.28:
                if robot.move([float(mid_xy[0]), float(mid_xy[1]), z_hook], yaw_cmd):
                    last_xy = mid_xy
            return last_xy, False
    return last_xy, True


def execute_pull(robot, ctx):
    base_xy = np.asarray(ctx.get('base_xy', np.array([-0.615, 0.0])), dtype=float)
    cube_xy = np.asarray(ctx['cube_xyz'][:2], dtype=float)
    tcp_start = np.asarray(ctx['hook_tcp_xy'], dtype=float)
    phi = float(ctx['hook_phi'])
    yaw_cmd = float(ctx['hook_yaw_cmd'])
    z_hook = float(ctx['hook_z'])
    lx_c = float(ctx.get('hook_lx_c', 0.106))
    ly_c = float(ctx.get('hook_ly_c', 0.066))

    to_base = base_xy - cube_xy
    dist = float(np.linalg.norm(to_base))
    if dist < 1e-6:
        return
    u_radial = to_base / dist

    c = math.cos(phi)
    s = math.sin(phi)
    u_loc_y = -s * float(u_radial[0]) + c * float(u_radial[1])
    gap_x = max(0.0, (0.15 - lx_c) - 0.02)
    gap_y = max(0.0, (ly_c - 0.025) - 0.02)
    r_target = 0.44
    last_xy = tcp_start.copy()

    if u_loc_y >= 0.06 and u_loc_y <= math.sin(0.35):
        u_pull = u_radial
        cos_rad = max(0.5, float(np.dot(u_pull, u_radial)))
        pull_dist = min(0.55, max(0.0, (dist - r_target) / cos_rad + gap_x))
        last_xy, ok = move_pull_segment(robot, tcp_start, u_pull, pull_dist, z_hook, yaw_cmd, base_xy)
    else:
        alpha1 = 0.20
        ca1 = math.cos(alpha1)
        sa1 = math.sin(alpha1)
        u_seat = np.array([-c * ca1 - s * sa1, -s * ca1 + c * sa1], dtype=float)
        d_seat = max(0.10, (gap_y + 0.012) / sa1)
        d_seat = min(d_seat, 0.18)

        alpha2 = 0.06
        ca2 = math.cos(alpha2)
        sa2 = math.sin(alpha2)
        u_drag = np.array([-c * ca2 - s * sa2, -s * ca2 + c * sa2], dtype=float)

        cos_rad1 = max(0.5, float(np.dot(u_seat, u_radial)))
        cos_rad2 = max(0.5, float(np.dot(u_drag, u_radial)))
        total_need = max(0.0, dist - r_target)
        seg1 = min(d_seat, total_need / cos_rad1 + gap_x)
        seg1 = min(seg1, 0.18)
        last_xy, ok1 = move_pull_segment(robot, tcp_start, u_seat, seg1, z_hook, yaw_cmd, base_xy)
        if ok1:
            gained = max(0.0, seg1 - gap_x) * cos_rad1
            rem = max(0.0, total_need - gained)
            seg2 = min(0.42, rem / cos_rad2)
            last_xy, ok2 = move_pull_segment(robot, last_xy, u_drag, seg2, z_hook, yaw_cmd, base_xy)

    robot.move([float(last_xy[0]), float(last_xy[1]), z_hook + 0.11], yaw_cmd)


def pull(robot, ctx):
    if 'hook_tcp_xy' not in ctx:
        return
    base_xy = np.asarray(ctx.get('base_xy', np.array([-0.615, 0.0])), dtype=float)
    execute_pull(robot, ctx)
    for attempt in range(2):
        check = robot.find_color('blue')
        if check is None:
            tcp = np.asarray(ctx['hook_tcp_xy'], dtype=float)
            z_hook = float(ctx['hook_z'])
            yaw_cmd = float(ctx['hook_yaw_cmd'])
            robot.move([float(tcp[0]), float(tcp[1]), z_hook + 0.17], yaw_cmd)
            check = robot.find_color('blue')
            if check is None:
                break
        new_cube = np.array(check[0], dtype=float)
        new_yaw = float(check[1])
        dist = float(np.linalg.norm(new_cube[:2] - base_xy))
        if dist < 0.54:
            break
        ctx['cube_xyz'] = new_cube
        ctx['cube_yaw'] = new_yaw
        if execute_hook(robot, ctx):
            execute_pull(robot, ctx)
        else:
            break