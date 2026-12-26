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
    strict_top = pts[pts[:, 2] >= z_top - 0.008]
    if len(strict_top) >= 20:
        use_pts = strict_top
    else:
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

    return np.array([best_tx, best_ty, tool_z], dtype=float), norm_angle(best_yaw)


def cube_half_extent(phi, cube_yaw):
    if cube_yaw is None:
        return 0.0283
    d = float(phi) - float(cube_yaw)
    return 0.02 * (abs(math.cos(d)) + abs(math.sin(d)))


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
    ctx['grasp_x_local'] = 0.025


def grasp_tool(robot, ctx):
    tool_xyz = ctx['tool_xyz']
    tool_yaw = float(ctx['tool_yaw'])
    c = math.cos(tool_yaw)
    s = math.sin(tool_yaw)
    z_grasp = float(tool_xyz[2]) + 0.002
    z_hover = z_grasp + 0.12

    robot.open()
    chosen_gx = float(ctx.get('grasp_x_local', 0.025))
    gx_candidates = [chosen_gx, 0.04]
    grip_offset = 0.0
    grip_yaw = tool_yaw
    gx = float(tool_xyz[0]) + c * chosen_gx
    gy = float(tool_xyz[1]) + s * chosen_gx
    reached_hover = False

    for gx_try in gx_candidates:
        tx = float(tool_xyz[0]) + c * gx_try
        ty = float(tool_xyz[1]) + s * gx_try
        for off_try in (0.0, math.pi):
            yw_try = norm_angle(tool_yaw + off_try)
            if robot.move([tx, ty, z_hover], yw_try):
                chosen_gx = gx_try
                grip_offset = off_try
                grip_yaw = yw_try
                gx = tx
                gy = ty
                reached_hover = True
                break
        if reached_hover:
            break

    actual_z = z_grasp
    if not robot.move([gx, gy, z_grasp], grip_yaw):
        actual_z = z_grasp + 0.005
        robot.move([gx, gy, actual_z], grip_yaw)
    robot.close()
    robot.move([gx, gy, z_hover], grip_yaw)

    ctx['z_grasp'] = actual_z
    ctx['grip_yaw_offset'] = grip_offset
    ctx['grasp_x_local'] = chosen_gx


def try_hook_pose(robot, ctx, cube_xy, gx_local, grip_offset, lx_c, ly_c, phi, hover_levels, z_hook_levels):
    yaw_cmd = norm_angle(phi + grip_offset)
    rx_off = lx_c - gx_local
    ry_off = ly_c
    c = math.cos(phi)
    s = math.sin(phi)
    tcp_x = float(cube_xy[0]) - (c * rx_off - s * ry_off)
    tcp_y = float(cube_xy[1]) - (s * rx_off + c * ry_off)
    for z_hover in hover_levels:
        if robot.move([tcp_x, tcp_y, z_hover], yaw_cmd):
            for z_hook in z_hook_levels:
                if robot.move([tcp_x, tcp_y, z_hook], yaw_cmd):
                    ctx['hook_tcp_xy'] = np.array([tcp_x, tcp_y], dtype=float)
                    ctx['hook_phi'] = phi
                    ctx['hook_yaw_cmd'] = yaw_cmd
                    ctx['hook_z'] = z_hook
                    ctx['hook_lx_c'] = lx_c
                    ctx['hook_ly_c'] = ly_c
                    return True
            break
    return False


def execute_hook(robot, ctx):
    base_xy = np.asarray(ctx.get('base_xy', np.array([-0.615, 0.0])), dtype=float)
    cube_xy = np.asarray(ctx['cube_xyz'][:2], dtype=float)
    cube_yaw = ctx.get('cube_yaw', None)
    gx_local = float(ctx.get('grasp_x_local', 0.025))
    z_grasp = float(ctx.get('z_grasp', 0.027))
    grip_offset = float(ctx.get('grip_yaw_offset', 0.0))

    vec = cube_xy - base_xy
    phi_radial = math.atan2(float(vec[1]), float(vec[0]))
    hover_levels = [z_grasp + 0.10, z_grasp + 0.07, z_grasp + 0.14]
    z_hook_levels = [z_grasp + 0.008, z_grasp + 0.014]

    tier1_pockets = [(0.095, 0.066), (0.100, 0.064), (0.106, 0.064)]
    tier1_deltas = [0.10, 0.04, 0.0, -0.08, 0.18, -0.18]
    for lx_c, ly_c in tier1_pockets:
        for delta in tier1_deltas:
            phi = norm_angle(phi_radial + delta)
            he = cube_half_extent(phi, cube_yaw)
            if lx_c + he > 0.145 or ly_c - he < 0.030:
                continue
            if try_hook_pose(robot, ctx, cube_xy, gx_local, grip_offset, lx_c, ly_c, phi, hover_levels, z_hook_levels):
                return True

    reach_cands = []
    tier2_pockets = [(0.106, 0.064), (0.112, 0.064), (0.118, 0.068), (0.122, 0.072)]
    tier2_deltas = [-0.28, -0.38, -0.48, -0.58, -0.68, -0.78, 0.28, 0.40, 0.52]
    for lx_c, ly_c in tier2_pockets:
        rx_off = lx_c - gx_local
        ry_off = ly_c
        for delta in tier2_deltas:
            phi = norm_angle(phi_radial + delta)
            he = cube_half_extent(phi, cube_yaw)
            if lx_c + he > 0.148 or ly_c - he < 0.028:
                continue
            c = math.cos(phi)
            s = math.sin(phi)
            tcp_x = float(cube_xy[0]) - (c * rx_off - s * ry_off)
            tcp_y = float(cube_xy[1]) - (s * rx_off + c * ry_off)
            r_tcp = math.hypot(tcp_x - float(base_xy[0]), tcp_y - float(base_xy[1]))
            reach_cands.append((r_tcp, lx_c, ly_c, phi))

    reach_cands.sort(key=lambda item: item[0])
    seen = set()
    for r_tcp, lx_c, ly_c, phi in reach_cands:
        key = (round(lx_c, 3), round(ly_c, 3), round(phi, 2))
        if key in seen:
            continue
        seen.add(key)
        if try_hook_pose(robot, ctx, cube_xy, gx_local, grip_offset, lx_c, ly_c, phi, hover_levels, z_hook_levels):
            return True

    fallback_pockets = [(0.115, 0.070), (0.124, 0.076), (0.100, 0.068)]
    fallback_deltas = [-0.62, -0.50, -0.75, -0.35, -0.15, 0.05, 0.25, 0.45]
    for lx_c, ly_c in fallback_pockets:
        for delta in fallback_deltas:
            phi = norm_angle(phi_radial + delta)
            if try_hook_pose(robot, ctx, cube_xy, gx_local, grip_offset, lx_c, ly_c, phi, hover_levels, z_hook_levels):
                return True

    return False


def hook(robot, ctx):
    return execute_hook(robot, ctx)


def execute_pull(robot, ctx):
    base_xy = np.asarray(ctx.get('base_xy', np.array([-0.615, 0.0])), dtype=float)
    cube_xy = np.asarray(ctx['cube_xyz'][:2], dtype=float)
    cube_yaw = ctx.get('cube_yaw', None)
    tcp_start = np.asarray(ctx['hook_tcp_xy'], dtype=float)
    phi = float(ctx['hook_phi'])
    yaw_cmd = float(ctx['hook_yaw_cmd'])
    z_hook = float(ctx['hook_z'])
    lx_c = float(ctx.get('hook_lx_c', 0.100))

    to_base = base_xy - cube_xy
    dist = float(np.linalg.norm(to_base))
    if dist < 1e-6:
        return
    u_radial = to_base / dist

    c = math.cos(phi)
    s = math.sin(phi)
    u_loc_x = c * float(u_radial[0]) + s * float(u_radial[1])
    u_loc_y = -s * float(u_radial[0]) + c * float(u_radial[1])

    angle_loc = math.atan2(u_loc_y, -u_loc_x)
    angle_loc = max(0.06, min(0.35, angle_loc))
    p_loc_x = -math.cos(angle_loc)
    p_loc_y = math.sin(angle_loc)
    u_pull = np.array([c * p_loc_x - s * p_loc_y, s * p_loc_x + c * p_loc_y], dtype=float)

    cos_rad = max(0.5, float(np.dot(u_pull, u_radial)))
    he = cube_half_extent(phi, cube_yaw)
    gap = max(0.0, (0.15 - lx_c) - he)
    r_target = 0.44
    pull_dist = max(0.0, (dist - r_target) / cos_rad + gap)
    pull_dist = min(pull_dist, 0.58)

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

    robot.move([float(last_xy[0]), float(last_xy[1]), z_hook + 0.11], yaw_cmd)


def pull(robot, ctx):
    if 'hook_tcp_xy' not in ctx:
        return
    execute_pull(robot, ctx)
    base_xy = np.asarray(ctx.get('base_xy', np.array([-0.615, 0.0])), dtype=float)
    for retry in range(2):
        check = robot.find_color('blue')
        if check is None:
            break
        new_cube = np.array(check[0], dtype=float)
        if float(np.linalg.norm(new_cube[:2] - base_xy)) < 0.56:
            break
        ctx['cube_xyz'] = new_cube
        ctx['cube_yaw'] = float(check[1])
        if execute_hook(robot, ctx):
            execute_pull(robot, ctx)
        else:
            break