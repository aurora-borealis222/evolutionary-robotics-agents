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


def refine_pose(init_tx, init_ty, init_yaw, xy_fine, model_fine):
    best_tx = init_tx
    best_ty = init_ty
    best_yaw = init_yaw
    best_score = score_l_pose(best_tx, best_ty, best_yaw, xy_fine, model_fine)
    step_xy = 0.008
    step_yaw = 0.05
    for round_idx in range(7):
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
    top_pts = pts[pts[:, 2] >= z_top - 0.015]
    if len(top_pts) >= 20:
        use_pts = top_pts
    else:
        use_pts = pts
    tool_z = float(np.median(use_pts[:, 2]) - 0.025)
    tool_z = max(0.015, min(0.035, tool_z))
    xy = use_pts[:, :2]
    xy_coarse = voxel_downsample_2d(xy, 0.008)
    xy_fine = voxel_downsample_2d(xy, 0.005)
    model_coarse = make_l_model(15, 5, 5, 12)
    model_fine = make_l_model(21, 7, 7, 18)

    cx_mean = float(np.mean(xy_coarse[:, 0]))
    cy_mean = float(np.mean(xy_coarse[:, 1]))

    coarse_list = []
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
            coarse_list.append((sc, tx, ty, yw))

    coarse_list.sort(key=lambda item: item[0])
    seeds = []
    for sc, tx, ty, yw in coarse_list:
        diverse = True
        for stx, sty, syw in seeds:
            if abs(norm_angle(yw - syw)) <= 0.20 and math.hypot(tx - stx, ty - sty) <= 0.03:
                diverse = False
                break
        if diverse:
            seeds.append((tx, ty, yw))
            if len(seeds) >= 4:
                break

    best_score = 1e9
    best_tx = float(np.mean(xy[:, 0])) - 0.12045
    best_ty = float(np.mean(xy[:, 1])) - 0.01705
    best_yaw = 0.0
    for stx, sty, syw in seeds:
        sc, tx, ty, yw = refine_pose(stx, sty, syw, xy_fine, model_fine)
        if sc < best_score:
            best_score = sc
            best_tx = tx
            best_ty = ty
            best_yaw = yw

    return np.array([best_tx, best_ty, tool_z], dtype=float), norm_angle(best_yaw)


def perceive(robot, ctx):
    base_xy = np.array([-0.615, 0.0], dtype=float)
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
    ctx['base_xy'] = base_xy
    if 'cube_xyz' in ctx and float(np.linalg.norm(ctx['cube_xyz'][:2] - base_xy)) > 0.84:
        ctx['grasp_x_local'] = 0.035
    else:
        ctx['grasp_x_local'] = 0.04


def grasp_tool(robot, ctx):
    tool_xyz = ctx['tool_xyz']
    tool_yaw = float(ctx['tool_yaw'])
    gx_pref = float(ctx.get('grasp_x_local', 0.04))
    z_grasp = float(tool_xyz[2]) + 0.002
    z_hover = z_grasp + 0.12
    c = math.cos(tool_yaw)
    s = math.sin(tool_yaw)

    gx_candidates = [gx_pref]
    for g in (0.04, 0.035, 0.05, 0.03, 0.06):
        if abs(g - gx_pref) > 1e-4:
            gx_candidates.append(g)

    robot.open()
    grasped = False
    chosen_gx = gx_pref
    chosen_offset = 0.0
    chosen_z = z_grasp
    chosen_yaw = tool_yaw

    for gx_local in gx_candidates:
        gx = float(tool_xyz[0]) + c * gx_local
        gy = float(tool_xyz[1]) + s * gx_local
        for grip_offset in (0.0, math.pi):
            grip_yaw = norm_angle(tool_yaw + grip_offset)
            if not robot.move([gx, gy, z_hover], grip_yaw):
                continue
            for dz in (0.0, 0.004, -0.002):
                zg = z_grasp + dz
                if robot.move([gx, gy, zg], grip_yaw):
                    robot.close()
                    robot.move([gx, gy, z_hover], grip_yaw)
                    chosen_gx = gx_local
                    chosen_offset = grip_offset
                    chosen_z = zg
                    chosen_yaw = grip_yaw
                    grasped = True
                    break
            if grasped:
                break
        if grasped:
            break

    if not grasped:
        gx = float(tool_xyz[0]) + c * gx_pref
        gy = float(tool_xyz[1]) + s * gx_pref
        robot.move([gx, gy, z_hover], tool_yaw)
        robot.move([gx, gy, z_grasp + 0.005], tool_yaw)
        robot.close()
        robot.move([gx, gy, z_hover], tool_yaw)

    ctx['z_grasp'] = chosen_z
    ctx['grip_yaw_offset'] = chosen_offset
    ctx['grasp_x_local'] = chosen_gx
    ctx['grasp_yaw_cmd'] = chosen_yaw


def cube_half_width(cube_yaw, phi):
    theta = cube_yaw - phi
    return 0.02 * (abs(math.cos(theta)) + abs(math.sin(theta)))


def pull_vec_for_angle(phi, angle):
    ang = phi - angle
    return np.array([-math.cos(ang), -math.sin(ang)], dtype=float)


def execute_hook(robot, ctx, ly_bias=0.0, lx_bias=0.0, allow_negative=True):
    base_xy = np.asarray(ctx.get('base_xy', np.array([-0.615, 0.0])), dtype=float)
    cube_xy = np.asarray(ctx['cube_xyz'][:2], dtype=float)
    has_cube_yaw = 'cube_yaw' in ctx and ctx['cube_yaw'] is not None
    cube_yaw = float(ctx['cube_yaw']) if has_cube_yaw else 0.0
    gx_local = float(ctx.get('grasp_x_local', 0.04))
    z_grasp = float(ctx.get('z_grasp', 0.027))
    grip_offset = float(ctx.get('grip_yaw_offset', 0.0))

    vec = cube_xy - base_xy
    phi_radial = math.atan2(float(vec[1]), float(vec[0]))
    z_hook = max(0.030, min(z_grasp + 0.008, 0.036))
    hover_levels = [z_grasp + 0.10, z_grasp + 0.075]

    pos_deltas = [0.16, 0.10, 0.22, 0.06, 0.30, 0.0]
    neg_deltas = [-0.06, -0.14, -0.22, 0.38, -0.32]
    delta_groups = [pos_deltas]
    if allow_negative:
        delta_groups.append(neg_deltas)

    ly_base = max(0.052, min(0.073, 0.0625 + ly_bias))
    ly_candidates = [ly_base]
    if abs(ly_bias) < 1e-4:
        ly_candidates.extend([0.058, 0.067])

    for deltas in delta_groups:
        for lx_mode in (0, 1, 2, 3):
            for ly_c in ly_candidates:
                for delta in deltas:
                    phi = norm_angle(phi_radial + delta)
                    if has_cube_yaw:
                        hw = cube_half_width(cube_yaw, phi)
                    else:
                        hw = 0.025
                    lx_safe = max(0.104, min(0.118, 0.15 - hw - 0.015 + lx_bias))
                    if lx_mode == 0:
                        lx_c = lx_safe
                    elif lx_mode == 1:
                        lx_c = max(0.104, min(0.120, 0.112 + lx_bias))
                    elif lx_mode == 2:
                        lx_c = min(0.124, max(lx_safe + 0.006, 0.118))
                    else:
                        lx_c = min(0.126, 0.124)

                    if lx_c + hw > 0.149 and lx_mode < 3:
                        continue
                    rx_off = lx_c - gx_local
                    ry_off = ly_c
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
    if not execute_hook(robot, ctx, allow_negative=False):
        execute_hook(robot, ctx, allow_negative=True)


def move_pull_segment(robot, start_xy, u_dir, dist, z_hook, yaw_cmd, base_xy):
    if dist <= 1e-4:
        return start_xy.copy(), 0.0
    n_steps = max(1, int(math.ceil(dist / 0.035)))
    last_xy = start_xy.copy()
    moved = 0.0
    for step_idx in range(1, n_steps + 1):
        frac = float(step_idx) / n_steps
        target_xy = start_xy + u_dir * (dist * frac)
        if float(np.linalg.norm(target_xy - base_xy)) < 0.26:
            break
        if robot.move([float(target_xy[0]), float(target_xy[1]), z_hook], yaw_cmd):
            moved = float(np.linalg.norm(target_xy - start_xy))
            last_xy = target_xy
        else:
            mid_xy = 0.5 * (last_xy + target_xy)
            if float(np.linalg.norm(mid_xy - base_xy)) >= 0.26 and robot.move([float(mid_xy[0]), float(mid_xy[1]), z_hook], yaw_cmd):
                moved = float(np.linalg.norm(mid_xy - start_xy))
                last_xy = mid_xy
            break
    return last_xy, moved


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
    u_loc_x = c * float(u_radial[0]) + s * float(u_radial[1])
    u_loc_y = -s * float(u_radial[0]) + c * float(u_radial[1])
    delta = math.atan2(u_loc_y, -u_loc_x)

    gap = max(0.0, (0.15 - lx_c) - 0.02)
    r_target = 0.42
    last_xy = tcp_start.copy()

    if delta < 0.12:
        u_seat = pull_vec_for_angle(phi, 0.22)
        seat_dist = min(0.14, max(0.08, gap + 0.08))
        last_xy, moved_seat = move_pull_segment(robot, last_xy, u_seat, seat_dist, z_hook, yaw_cmd, base_xy)
        rem_radial = max(0.0, (dist - r_target) - moved_seat * max(0.5, float(np.dot(u_seat, u_radial))))
        u_main = pull_vec_for_angle(phi, max(0.12, min(0.35, delta)))
        cos_rad = max(0.5, float(np.dot(u_main, u_radial)))
        main_dist = min(0.50, max(0.0, rem_radial / cos_rad))
        last_xy, moved_main = move_pull_segment(robot, last_xy, u_main, main_dist, z_hook, yaw_cmd, base_xy)
    else:
        if delta <= 0.48:
            u_pull = u_radial
        else:
            u_pull = pull_vec_for_angle(phi, 0.42)
        cos_rad = max(0.5, float(np.dot(u_pull, u_radial)))
        pull_dist = min(0.58, max(0.0, (dist - r_target) / cos_rad + gap))
        last_xy, moved_main = move_pull_segment(robot, last_xy, u_pull, pull_dist, z_hook, yaw_cmd, base_xy)

    robot.move([float(last_xy[0]), float(last_xy[1]), z_hook + 0.11], yaw_cmd)
    ctx['last_pull_xy'] = last_xy


def pull(robot, ctx):
    if 'hook_tcp_xy' not in ctx:
        if not execute_hook(robot, ctx, allow_negative=True):
            return
    execute_pull(robot, ctx)
    base_xy = np.asarray(ctx.get('base_xy', np.array([-0.615, 0.0])), dtype=float)
    retry_offsets = [(0.010, -0.004), (-0.010, 0.004)]

    for retry_idx in range(2):
        old_cube = np.asarray(ctx['cube_xyz'][:2], dtype=float)
        check = robot.find_color('blue')
        if check is None and 'last_pull_xy' in ctx:
            lp = ctx['last_pull_xy']
            z_clear = float(ctx.get('hook_z', 0.035)) + 0.14
            yaw_cmd = float(ctx.get('hook_yaw_cmd', 0.0))
            to_b = base_xy - lp
            d_b = float(np.linalg.norm(to_b))
            if d_b > 0.35:
                back_xy = lp + (to_b / d_b) * 0.08
                robot.move([float(back_xy[0]), float(back_xy[1]), z_clear], yaw_cmd)
            check = robot.find_color('blue')
        if check is None:
            break
        new_cube = np.array(check[0], dtype=float)
        new_dist = float(np.linalg.norm(new_cube[:2] - base_xy))
        if new_dist < 0.56:
            ctx['cube_xyz'] = new_cube
            ctx['cube_yaw'] = float(check[1])
            break
        moved = float(np.linalg.norm(new_cube[:2] - old_cube))
        ctx['cube_xyz'] = new_cube
        ctx['cube_yaw'] = float(check[1])
        if moved < 0.03:
            ly_bias, lx_bias = retry_offsets[retry_idx]
        else:
            ly_bias, lx_bias = 0.0, 0.0
        if execute_hook(robot, ctx, ly_bias=ly_bias, lx_bias=lx_bias, allow_negative=True):
            execute_pull(robot, ctx)
        else:
            break