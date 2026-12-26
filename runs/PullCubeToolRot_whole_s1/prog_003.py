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


def score_l_pose(tx, ty, yaw, xy_ds, model_xy, cap):
    c = math.cos(yaw)
    s = math.sin(yaw)
    dx = xy_ds[:, 0] - tx
    dy = xy_ds[:, 1] - ty
    lx = c * dx + s * dy
    ly = -s * dx + c * dy
    d_out_sq = np.minimum(dist_to_l_sq(lx, ly), cap)
    diff_x = model_xy[:, 0:1] - lx[np.newaxis, :]
    diff_y = model_xy[:, 1:2] - ly[np.newaxis, :]
    d_m2p_sq = np.minimum(np.min(diff_x * diff_x + diff_y * diff_y, axis=1), cap)
    return float(np.mean(d_out_sq) + np.mean(d_m2p_sq))


def refine_l_pose(tx0, ty0, yaw0, xy_fine, model_fine, cap_fine):
    best_tx = tx0
    best_ty = ty0
    best_yaw = yaw0
    best_score = score_l_pose(best_tx, best_ty, best_yaw, xy_fine, model_fine, cap_fine)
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
                        sc = score_l_pose(
                            cur_tx + dx,
                            cur_ty + dy,
                            cur_yaw + dyaw,
                            xy_fine,
                            model_fine,
                            cap_fine,
                        )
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
    top_pts = pts[pts[:, 2] >= z_top - 0.012]
    if len(top_pts) < 20:
        top_pts = pts[pts[:, 2] >= z_top - 0.020]
    if len(top_pts) >= 20:
        use_pts = top_pts
    else:
        use_pts = pts

    tool_z = float(np.clip(np.median(use_pts[:, 2]) - 0.025, 0.018, 0.032))
    xy = use_pts[:, :2]
    xy_coarse = voxel_downsample_2d(xy, 0.008)
    xy_fine = voxel_downsample_2d(xy, 0.005)
    model_coarse = make_l_model(15, 5, 5, 12)
    model_fine = make_l_model(21, 7, 7, 18)

    cap_coarse = 0.08 * 0.08
    cap_fine = 0.03 * 0.03

    cx_mean = float(np.mean(xy_coarse[:, 0]))
    cy_mean = float(np.mean(xy_coarse[:, 1]))

    coarse_results = []
    for yaw in np.linspace(-1.15, 1.15, 47):
        yw = float(yaw)
        c = math.cos(yw)
        s = math.sin(yw)
        rx = c * xy_coarse[:, 0] + s * xy_coarse[:, 1]
        ry = -s * xy_coarse[:, 0] + c * xy_coarse[:, 1]
        x_lo1 = float(np.percentile(rx, 1))
        x_hi1 = float(np.percentile(rx, 99))
        y_lo1 = float(np.percentile(ry, 1))
        y_hi1 = float(np.percentile(ry, 99))
        x_lo2 = float(np.percentile(rx, 2))
        x_hi2 = float(np.percentile(rx, 98))
        y_lo2 = float(np.percentile(ry, 2))
        y_hi2 = float(np.percentile(ry, 98))
        loc_candidates = [
            (0.5 * (x_lo1 + x_hi1) - 0.1, 0.5 * (y_lo1 + y_hi1) - 0.0375),
            (0.5 * (x_lo2 + x_hi2) - 0.1, 0.5 * (y_lo2 + y_hi2) - 0.0375),
            (c * cx_mean + s * cy_mean - 0.12045, -s * cx_mean + c * cy_mean - 0.01705),
        ]
        best_sc_y = 1e9
        best_tx_y = 0.0
        best_ty_y = 0.0
        for lx0, ly0 in loc_candidates:
            tx = c * lx0 - s * ly0
            ty = s * lx0 + c * ly0
            sc = score_l_pose(tx, ty, yw, xy_coarse, model_coarse, cap_coarse)
            if sc < best_sc_y:
                best_sc_y = sc
                best_tx_y = tx
                best_ty_y = ty
        coarse_results.append((best_sc_y, best_tx_y, best_ty_y, yw))

    coarse_results.sort(key=lambda item: item[0])
    seeds = []
    for item in coarse_results:
        if all(abs(norm_angle(item[3] - s_item[3])) > 0.15 for s_item in seeds):
            seeds.append(item)
            if len(seeds) >= 3:
                break

    best_score = 1e9
    best_tx = float(np.mean(xy[:, 0])) - 0.12045
    best_ty = float(np.mean(xy[:, 1])) - 0.01705
    best_yaw = 0.0
    for sc0, tx0, ty0, yw0 in seeds:
        sc, tx, ty, yw = refine_l_pose(tx0, ty0, yw0, xy_fine, model_fine, cap_fine)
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


def grasp_tool(robot, ctx):
    tool_xyz = ctx['tool_xyz']
    tool_yaw = float(ctx['tool_yaw'])
    base_xy = np.asarray(ctx.get('base_xy', np.array([-0.615, 0.0])), dtype=float)
    cube_xy = np.asarray(ctx['cube_xyz'][:2], dtype=float)
    dist_cube = float(np.linalg.norm(cube_xy - base_xy))

    if dist_cube > 0.72:
        gx_candidates = [0.032, 0.04, 0.05, 0.06]
    else:
        gx_candidates = [0.045, 0.04, 0.032, 0.055]

    c = math.cos(tool_yaw)
    s = math.sin(tool_yaw)
    z_grasp = float(tool_xyz[2]) + 0.002
    z_hover = z_grasp + 0.12

    robot.open()
    chosen_gx = gx_candidates[0]
    chosen_offset = 0.0
    chosen_z = z_grasp
    grasped = False

    for gx_local in gx_candidates:
        gx = float(tool_xyz[0]) + c * gx_local
        gy = float(tool_xyz[1]) + s * gx_local
        for grip_offset in (0.0, math.pi):
            grip_yaw = norm_angle(tool_yaw + grip_offset)
            if not robot.move([gx, gy, z_hover], grip_yaw):
                continue
            for zg in (z_grasp, z_grasp + 0.005):
                if robot.move([gx, gy, zg], grip_yaw):
                    robot.close()
                    robot.move([gx, gy, z_hover], grip_yaw)
                    chosen_gx = gx_local
                    chosen_offset = grip_offset
                    chosen_z = zg
                    grasped = True
                    break
            if grasped:
                break
        if grasped:
            break

    if not grasped:
        gx_local = 0.04
        gx = float(tool_xyz[0]) + c * gx_local
        gy = float(tool_xyz[1]) + s * gx_local
        robot.move([gx, gy, z_hover], tool_yaw)
        robot.move([gx, gy, z_grasp], tool_yaw)
        robot.close()
        robot.move([gx, gy, z_hover], tool_yaw)
        chosen_gx = gx_local
        chosen_offset = 0.0
        chosen_z = z_grasp

    ctx['z_grasp'] = chosen_z
    ctx['grip_yaw_offset'] = chosen_offset
    ctx['grasp_x_local'] = chosen_gx


def execute_hook(robot, ctx, attempt=0):
    base_xy = np.asarray(ctx.get('base_xy', np.array([-0.615, 0.0])), dtype=float)
    cube_xy = np.asarray(ctx['cube_xyz'][:2], dtype=float)
    gx_local = float(ctx.get('grasp_x_local', 0.04))
    z_grasp = float(ctx.get('z_grasp', 0.027))
    grip_offset = float(ctx.get('grip_yaw_offset', 0.0))

    vec = cube_xy - base_xy
    dist_cube = float(np.linalg.norm(vec))
    phi_radial = math.atan2(float(vec[1]), float(vec[0]))
    z_hook_levels = [z_grasp + 0.006, z_grasp + 0.010]
    hover_levels = [z_grasp + 0.105, z_grasp + 0.08]

    if attempt == 0:
        if dist_cube > 0.72:
            lx_candidates = [0.112, 0.120, 0.126, 0.102, 0.092]
        else:
            lx_candidates = [0.092, 0.102, 0.112, 0.120, 0.126]
        ly_candidates = [0.0625, 0.058, 0.068]
        delta_candidates = [0.12, 0.06, 0.18, 0.0, 0.26, -0.06, -0.14]
    elif attempt == 1:
        lx_candidates = [0.100, 0.090, 0.112, 0.122, 0.126]
        ly_candidates = [0.065, 0.056, 0.0625]
        delta_candidates = [0.18, 0.25, 0.10, 0.02, 0.34, -0.06, -0.15]
    else:
        lx_candidates = [0.108, 0.095, 0.118, 0.125]
        ly_candidates = [0.056, 0.068, 0.0625]
        delta_candidates = [0.22, 0.14, 0.05, 0.32, -0.08, -0.16]

    for ly_c in ly_candidates:
        ry_off = ly_c
        for lx_c in lx_candidates:
            rx_off = lx_c - gx_local
            for delta in delta_candidates:
                phi = norm_angle(phi_radial + delta)
                yaw_cmd = norm_angle(phi + grip_offset)
                c = math.cos(phi)
                s = math.sin(phi)
                tcp_x = float(cube_xy[0]) - (c * rx_off - s * ry_off)
                tcp_y = float(cube_xy[1]) - (s * rx_off + c * ry_off)
                for z_hover in hover_levels:
                    if not robot.move([tcp_x, tcp_y, z_hover], yaw_cmd):
                        continue
                    for z_hook in z_hook_levels:
                        if robot.move([tcp_x, tcp_y, z_hook], yaw_cmd):
                            ctx['hook_tcp_xy'] = np.array([tcp_x, tcp_y], dtype=float)
                            ctx['hook_phi'] = phi
                            ctx['hook_yaw_cmd'] = yaw_cmd
                            ctx['hook_z'] = z_hook
                            ctx['hook_lx_c'] = lx_c
                            return True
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
    lx_c = float(ctx.get('hook_lx_c', 0.112))

    to_base = base_xy - cube_xy
    dist = float(np.linalg.norm(to_base))
    if dist < 1e-6:
        return
    u_radial = to_base / dist

    c = math.cos(phi)
    s = math.sin(phi)
    u_handle = np.array([-c, -s], dtype=float)
    u_loc_y = -s * float(u_radial[0]) + c * float(u_radial[1])
    if u_loc_y >= 0.0:
        u_pull = u_radial
    else:
        u_pull = u_handle

    cos_rad = max(0.5, float(np.dot(u_pull, u_radial)))
    gap = max(0.0, (0.15 - lx_c) - 0.02)
    r_target = 0.42
    pull_dist = max(0.0, (dist - r_target) / cos_rad + gap)
    pull_dist = min(pull_dist, 0.58)

    step_len = 0.03
    traveled = 0.0
    cur_xy = tcp_start.copy()
    fail_count = 0

    while traveled < pull_dist - 1e-4 and fail_count < 3:
        ds = min(step_len, pull_dist - traveled)
        p_xy = cur_xy + u_pull * ds
        if float(np.linalg.norm(p_xy - base_xy)) < 0.26:
            break
        if robot.move([float(p_xy[0]), float(p_xy[1]), z_hook], yaw_cmd):
            cur_xy = p_xy
            traveled += ds
            fail_count = 0
        else:
            p_half = cur_xy + u_pull * (0.5 * ds)
            if float(np.linalg.norm(p_half - base_xy)) >= 0.26 and robot.move(
                [float(p_half[0]), float(p_half[1]), z_hook], yaw_cmd
            ):
                cur_xy = p_half
                traveled += 0.5 * ds
                fail_count = 0
            else:
                p_alt = cur_xy + u_handle * (0.5 * ds)
                if float(np.linalg.norm(p_alt - base_xy)) >= 0.26 and robot.move(
                    [float(p_alt[0]), float(p_alt[1]), z_hook], yaw_cmd
                ):
                    cur_xy = p_alt
                    traveled += 0.5 * ds
                    u_pull = u_handle
                    fail_count = 0
                else:
                    fail_count += 1

    robot.move([float(cur_xy[0]), float(cur_xy[1]), z_hook + 0.13], yaw_cmd)


def pull(robot, ctx):
    if 'hook_tcp_xy' not in ctx:
        return
    base_xy = np.asarray(ctx.get('base_xy', np.array([-0.615, 0.0])), dtype=float)
    execute_pull(robot, ctx)

    for retry_idx in range(1, 3):
        check = robot.find_color('blue')
        if check is None:
            break
        new_cube = np.array(check[0], dtype=float)
        new_dist = float(np.linalg.norm(new_cube[:2] - base_xy))
        if new_dist < 0.56:
            ctx['cube_xyz'] = new_cube
            break
        ctx['cube_xyz'] = new_cube
        if execute_hook(robot, ctx, attempt=retry_idx):
            execute_pull(robot, ctx)
        else:
            break