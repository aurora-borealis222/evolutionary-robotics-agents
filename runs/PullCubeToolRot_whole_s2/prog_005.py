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


def fit_tool_pose(pts, return_score=False):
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
    top_pts_tight = pts[pts[:, 2] >= z_top - 0.012]
    top_pts = pts[pts[:, 2] >= z_top - 0.015]
    if len(top_pts_tight) >= 30:
        use_pts = top_pts_tight
    elif len(top_pts) >= 20:
        use_pts = top_pts
    else:
        use_pts = pts
    tool_z = float(np.median(use_pts[:, 2]) - 0.025)
    xy = use_pts[:, :2]
    xy_coarse = voxel_downsample_2d(xy, 0.008)
    xy_fine = voxel_downsample_2d(xy, 0.005)
    model_coarse = make_l_model(15, 5, 5, 12)
    model_fine = make_l_model(21, 7, 7, 18)

    best_score = 1e9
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
        loc_candidates = [
            (0.5 * (x_lo + x_hi) - 0.1, 0.5 * (y_lo + y_hi) - 0.0375),
            (c * cx_mean + s * cy_mean - 0.12045, -s * cx_mean + c * cy_mean - 0.01705),
        ]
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

    pose_xyz = np.array([best_tx, best_ty, tool_z], dtype=float)
    pose_yaw = norm_angle(best_yaw)
    if return_score:
        return pose_xyz, pose_yaw, best_score
    return pose_xyz, pose_yaw


def cube_half_extent_along(rel_yaw):
    return 0.02 * (abs(math.cos(rel_yaw)) + abs(math.sin(rel_yaw)))


def perceive(robot, ctx):
    cube_res = robot.find_color('blue')
    if cube_res is not None:
        ctx['cube_xyz'] = np.array(cube_res[0], dtype=float)
        ctx['cube_yaw'] = float(cube_res[1])

    tool_xyz = None
    tool_yaw = None
    raw_pts = robot.color_points('red')
    if raw_pts is not None:
        pts = np.asarray(raw_pts, dtype=float)
        if pts.ndim == 2 and pts.shape[1] >= 3 and len(pts) >= 10:
            fit = fit_tool_pose(pts[:, :3])
            if fit is not None:
                tool_xyz, tool_yaw = fit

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
    ctx['grasp_x_local'] = 0.035
    ctx['grasp_y_local'] = 0.0


def verify_and_update_grasp(robot, ctx, gx, gy, grip_yaw, grip_offset, gx_local, z_grasp):
    raw_pts = robot.color_points('red')
    if raw_pts is None:
        return True
    pts = np.asarray(raw_pts, dtype=float)
    if pts.ndim != 2 or pts.shape[1] < 3 or len(pts) < 15:
        return True
    fit = fit_tool_pose(pts[:, :3], return_score=True)
    if fit is None:
        return True
    actual_xyz, actual_yaw, fit_score = fit
    if float(actual_xyz[2]) < z_grasp + 0.035:
        return False
    expected_yaw = norm_angle(grip_yaw - grip_offset)
    yaw_diff = abs(norm_angle(actual_yaw - expected_yaw))
    c_act = math.cos(actual_yaw)
    s_act = math.sin(actual_yaw)
    dx = gx - float(actual_xyz[0])
    dy = gy - float(actual_xyz[1])
    act_gx_loc = c_act * dx + s_act * dy
    act_gy_loc = -s_act * dx + c_act * dy
    if (
        fit_score < 0.00025
        and yaw_diff < 0.35
        and abs(act_gx_loc - gx_local) < 0.04
        and abs(act_gy_loc) < 0.035
        and 0.005 <= act_gx_loc <= 0.145
    ):
        ctx['grasp_x_local'] = float(act_gx_loc)
        ctx['grasp_y_local'] = float(act_gy_loc)
        ctx['grip_yaw_offset'] = norm_angle(grip_yaw - actual_yaw)
    return True


def grasp_tool(robot, ctx):
    tool_xyz = np.asarray(ctx['tool_xyz'], dtype=float)
    tool_yaw = float(ctx['tool_yaw'])
    base_xy = np.asarray(ctx.get('base_xy', np.array([-0.615, 0.0])), dtype=float)
    cube_xy = np.asarray(ctx['cube_xyz'][:2], dtype=float)
    cube_dist = float(np.linalg.norm(cube_xy - base_xy))

    if cube_dist > 0.85:
        gx_candidates = [0.025, 0.032, 0.040, 0.050]
    else:
        gx_candidates = [0.040, 0.030, 0.050, 0.025]

    z_base = float(tool_xyz[2])
    z_grasp_nom = min(0.038, max(0.022, z_base + 0.002))
    c = math.cos(tool_yaw)
    s = math.sin(tool_yaw)

    for attempt in range(2):
        used_gx = None
        used_gy = None
        used_gy_loc = 0.0
        used_gx_loc = gx_candidates[0]
        used_z = z_grasp_nom
        used_offset = 0.0
        used_yaw = tool_yaw
        grasped = False

        for gx_loc in gx_candidates:
            gx = float(tool_xyz[0]) + c * gx_loc
            gy = float(tool_xyz[1]) + s * gx_loc
            for off_try in (0.0, math.pi):
                yaw_try = norm_angle(tool_yaw + off_try)
                z_hover = z_grasp_nom + 0.12
                robot.open()
                if not robot.move([gx, gy, z_hover], yaw_try):
                    continue
                z_reached = None
                for z_try in (z_grasp_nom, z_grasp_nom + 0.004, z_grasp_nom - 0.002):
                    if robot.move([gx, gy, z_try], yaw_try):
                        z_reached = z_try
                        break
                if z_reached is None:
                    continue
                robot.close()
                robot.move([gx, gy, z_hover], yaw_try)
                used_gx = gx
                used_gy = gy
                used_gx_loc = gx_loc
                used_gy_loc = 0.0
                used_z = z_reached
                used_offset = off_try
                used_yaw = yaw_try
                grasped = True
                break
            if grasped:
                break

        if not grasped:
            continue

        ctx['z_grasp'] = float(used_z)
        ctx['grip_yaw_offset'] = float(used_offset)
        ctx['grasp_x_local'] = float(used_gx_loc)
        ctx['grasp_y_local'] = float(used_gy_loc)

        if attempt == 0:
            ok = verify_and_update_grasp(
                robot, ctx, used_gx, used_gy, used_yaw, used_offset, used_gx_loc, used_z
            )
            if ok:
                break
            raw_pts = robot.color_points('red')
            if raw_pts is not None:
                pts = np.asarray(raw_pts, dtype=float)
                if pts.ndim == 2 and pts.shape[1] >= 3 and len(pts) >= 10:
                    fit = fit_tool_pose(pts[:, :3])
                    if fit is not None:
                        tool_xyz, tool_yaw = fit
                        c = math.cos(tool_yaw)
                        s = math.sin(tool_yaw)
                        z_grasp_nom = min(0.038, max(0.022, float(tool_xyz[2]) + 0.002))
        else:
            break


def execute_hook(robot, ctx, prefer_larger_delta=False):
    base_xy = np.asarray(ctx.get('base_xy', np.array([-0.615, 0.0])), dtype=float)
    cube_xy = np.asarray(ctx['cube_xyz'][:2], dtype=float)
    cube_yaw = float(ctx.get('cube_yaw', 0.0))
    gx_local = float(ctx.get('grasp_x_local', 0.035))
    gy_local = float(ctx.get('grasp_y_local', 0.0))
    z_grasp = float(ctx.get('z_grasp', 0.027))
    grip_offset = float(ctx.get('grip_yaw_offset', 0.0))

    vec = cube_xy - base_xy
    phi_radial = math.atan2(float(vec[1]), float(vec[0]))

    hook_z_levels = [z_grasp + 0.006, z_grasp + 0.011]
    hover_levels = [z_grasp + 0.10, z_grasp + 0.075, z_grasp + 0.060]

    if prefer_larger_delta:
        tiers = [
            ([0.16, 0.22, 0.12, 0.28, 0.08], [0.012, 0.008]),
            ([0.04, 0.0, 0.35, 0.42], [0.010, 0.006]),
            ([-0.06, -0.12, -0.20, 0.50], [0.008, 0.005]),
        ]
    else:
        tiers = [
            ([0.10, 0.14, 0.06, 0.20, 0.02], [0.012, 0.008]),
            ([0.0, 0.26, 0.34, -0.05], [0.010, 0.005]),
            ([-0.10, -0.18, -0.25, 0.45], [0.008, 0.004]),
        ]

    for deltas, clearances in tiers:
        for delta in deltas:
            phi = norm_angle(phi_radial + delta)
            yaw_cmd = norm_angle(phi + grip_offset)
            half_proj = cube_half_extent_along(cube_yaw - phi)
            c = math.cos(phi)
            s = math.sin(phi)
            ly_candidates = [0.0625]
            ly_tight = 0.025 + half_proj + 0.008
            if ly_tight < 0.060:
                ly_candidates = [max(0.055, ly_tight), 0.0625]
            if delta < 0.0:
                ly_candidates = [0.058, 0.0625]

            for clr in clearances:
                lx_hi = min(0.126, 0.15 - half_proj - clr)
                lx_lo = min(lx_hi, max(0.108, lx_hi - 0.010))
                lx_candidates = [lx_hi]
                if lx_lo < lx_hi - 0.002:
                    lx_candidates.append(lx_lo)

                for lx_c in lx_candidates:
                    rx_off = lx_c - gx_local
                    for ly_c in ly_candidates:
                        ry_off = ly_c - gy_local
                        tcp_x = float(cube_xy[0]) - (c * rx_off - s * ry_off)
                        tcp_y = float(cube_xy[1]) - (s * rx_off + c * ry_off)
                        for z_hover in hover_levels:
                            if robot.move([tcp_x, tcp_y, z_hover], yaw_cmd):
                                for z_hook in hook_z_levels:
                                    if robot.move([tcp_x, tcp_y, z_hook], yaw_cmd):
                                        ctx['hook_tcp_xy'] = np.array([tcp_x, tcp_y], dtype=float)
                                        ctx['hook_phi'] = phi
                                        ctx['hook_yaw_cmd'] = yaw_cmd
                                        ctx['hook_z'] = z_hook
                                        ctx['hook_lx_c'] = lx_c
                                        ctx['hook_half_proj'] = half_proj
                                        return True
                                robot.move([tcp_x, tcp_y, z_hover], yaw_cmd)
    return False


def hook(robot, ctx):
    execute_hook(robot, ctx, prefer_larger_delta=False)


def execute_pull(robot, ctx):
    base_xy = np.asarray(ctx.get('base_xy', np.array([-0.615, 0.0])), dtype=float)
    cube_xy = np.asarray(ctx['cube_xyz'][:2], dtype=float)
    tcp_start = np.asarray(ctx['hook_tcp_xy'], dtype=float)
    phi = float(ctx['hook_phi'])
    yaw_cmd = float(ctx['hook_yaw_cmd'])
    z_hook = float(ctx['hook_z'])
    lx_c = float(ctx.get('hook_lx_c', 0.116))
    half_proj = float(ctx.get('hook_half_proj', 0.022))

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
    gap = max(0.0, (0.15 - lx_c) - half_proj)
    r_target = 0.42
    pull_dist = max(0.0, (dist - r_target) / cos_rad + gap)
    pull_dist = min(pull_dist, 0.58)

    n_steps = max(1, int(math.ceil(pull_dist / 0.035)))
    last_xy = tcp_start.copy()
    prev_xy = tcp_start.copy()
    for step_idx in range(1, n_steps + 1):
        frac = float(step_idx) / n_steps
        p_xy = tcp_start + u_pull * (pull_dist * frac)
        if float(np.linalg.norm(p_xy - base_xy)) < 0.26:
            break
        if robot.move([float(p_xy[0]), float(p_xy[1]), z_hook], yaw_cmd):
            prev_xy = last_xy
            last_xy = p_xy
        else:
            mid_xy = 0.5 * (last_xy + p_xy)
            if float(np.linalg.norm(mid_xy - base_xy)) >= 0.26:
                if robot.move([float(mid_xy[0]), float(mid_xy[1]), z_hook], yaw_cmd):
                    last_xy = mid_xy
            break

    if float(np.linalg.norm(last_xy - tcp_start)) < 0.02 and u_loc_y >= 0.0:
        alt_pull = np.array([-c, -s], dtype=float)
        n_alt = max(1, int(math.ceil(min(pull_dist, 0.45) / 0.035)))
        for step_idx in range(1, n_alt + 1):
            frac = float(step_idx) / n_alt
            p_xy = last_xy + alt_pull * (min(pull_dist, 0.45) * frac)
            if float(np.linalg.norm(p_xy - base_xy)) < 0.26:
                break
            if robot.move([float(p_xy[0]), float(p_xy[1]), z_hook], yaw_cmd):
                prev_xy = last_xy
                last_xy = p_xy
            else:
                break

    for dz in (0.10, 0.08, 0.12):
        if robot.move([float(last_xy[0]), float(last_xy[1]), z_hook + dz], yaw_cmd):
            break


def pull(robot, ctx):
    base_xy = np.asarray(ctx.get('base_xy', np.array([-0.615, 0.0])), dtype=float)
    if 'hook_tcp_xy' not in ctx:
        if not execute_hook(robot, ctx, prefer_larger_delta=False):
            return
    execute_pull(robot, ctx)

    for retry_idx in range(2):
        check = robot.find_color('blue')
        if check is None:
            break
        new_cube = np.array(check[0], dtype=float)
        new_yaw = float(check[1])
        dist_now = float(np.linalg.norm(new_cube[:2] - base_xy))
        if dist_now < 0.56:
            break
        ctx['cube_xyz'] = new_cube
        ctx['cube_yaw'] = new_yaw
        if not execute_hook(robot, ctx, prefer_larger_delta=True):
            break
        execute_pull(robot, ctx)