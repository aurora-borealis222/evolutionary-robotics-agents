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


def build_dist_sq_grid(xy, res, pad, cap):
    min_x = float(np.min(xy[:, 0])) - pad
    min_y = float(np.min(xy[:, 1])) - pad
    max_x = float(np.max(xy[:, 0])) + pad
    max_y = float(np.max(xy[:, 1])) + pad
    nx = max(2, int(math.ceil((max_x - min_x) / res)) + 1)
    ny = max(2, int(math.ceil((max_y - min_y) / res)) + 1)
    if nx > 120 or ny > 120:
        return None
    gx = min_x + np.arange(nx) * res
    gy = min_y + np.arange(ny) * res
    ggx, ggy = np.meshgrid(gx, gy, indexing='ij')
    pts_g = np.column_stack((ggx.ravel(), ggy.ravel()))
    d2 = np.full(len(pts_g), cap, dtype=float)
    chunk = 1000
    for i in range(0, len(pts_g), chunk):
        pg = pts_g[i:i + chunk]
        dx = pg[:, 0:1] - xy[np.newaxis, :, 0]
        dy = pg[:, 1:2] - xy[np.newaxis, :, 1]
        d2[i:i + chunk] = np.minimum(np.min(dx * dx + dy * dy, axis=1), cap)
    return d2.reshape((nx, ny)), min_x, min_y, res, nx, ny


def extract_top_points(pts):
    finite = np.all(np.isfinite(pts), axis=1)
    pts = pts[finite]
    if len(pts) < 10:
        return None, None
    for rad in (0.40, 0.25):
        if len(pts) < 10:
            return None, None
        med_xy = np.median(pts[:, :2], axis=0)
        r_xy = np.linalg.norm(pts[:, :2] - med_xy, axis=1)
        kept = pts[r_xy < rad]
        if len(kept) >= 10:
            pts = kept
    med_z = float(np.median(pts[:, 2]))
    z_band = pts[np.abs(pts[:, 2] - med_z) < 0.06]
    if len(z_band) >= 10:
        pts = z_band
    z_hi = float(np.percentile(pts[:, 2], 95))
    top_pts = pts[pts[:, 2] >= z_hi - 0.015]
    if len(top_pts) >= 10:
        use_pts = top_pts
    else:
        top_pts = pts[pts[:, 2] >= z_hi - 0.025]
        use_pts = top_pts if len(top_pts) >= 10 else pts
    z_vals = use_pts[:, 2]
    z_top_est = float(np.median(z_vals))
    if z_hi - z_top_est > 0.005:
        tight_top = use_pts[z_vals >= z_hi - 0.008]
        if len(tight_top) >= 10:
            z_top_est = float(np.median(tight_top[:, 2]))
    tool_z = z_top_est - 0.025
    return use_pts, tool_z


def refine_pose(init_tx, init_ty, init_yaw, xy_pts, model_xy, step_xy, step_yaw, n_rounds, cap):
    best_tx = init_tx
    best_ty = init_ty
    best_yaw = norm_angle(init_yaw)
    best_score = score_l_pose(best_tx, best_ty, best_yaw, xy_pts, model_xy, cap)
    for round_idx in range(n_rounds):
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
                            xy_pts,
                            model_xy,
                            cap,
                        )
                        if sc < best_score:
                            best_score = sc
                            best_tx = cur_tx + dx
                            best_ty = cur_ty + dy
                            best_yaw = norm_angle(cur_yaw + dyaw)
                            improved = True
        step_xy *= 0.5
        step_yaw *= 0.5
    return best_tx, best_ty, best_yaw, best_score


def fit_tool_pose(pts):
    use_pts, tool_z = extract_top_points(pts)
    if use_pts is None:
        return None
    xy = use_pts[:, :2]
    xy_coarse = voxel_downsample_2d(xy, 0.007)
    xy_fine = voxel_downsample_2d(xy, 0.005)
    if len(xy_coarse) < 5 or len(xy_fine) < 5:
        return None
    if len(xy_coarse) > 450:
        idx_c = np.linspace(0, len(xy_coarse) - 1, 450).astype(np.int64)
        xy_coarse = xy_coarse[idx_c]
    if len(xy_fine) > 600:
        idx_f = np.linspace(0, len(xy_fine) - 1, 600).astype(np.int64)
        xy_fine = xy_fine[idx_f]

    model_grid = make_l_model(10, 4, 4, 8)
    model_coarse = make_l_model(14, 5, 5, 11)
    model_fine = make_l_model(18, 6, 6, 14)
    model_polish = make_l_model(24, 8, 8, 18)

    cap_coarse = 0.04 * 0.04
    cap_polish = 0.025 * 0.025

    cx_mean = float(np.mean(xy_coarse[:, 0]))
    cy_mean = float(np.mean(xy_coarse[:, 1]))
    yaws = np.linspace(-math.pi, math.pi, 72, endpoint=False)

    grid_info = build_dist_sq_grid(xy_coarse, 0.005, 0.05, cap_coarse)
    coarse_list = []

    if grid_info is not None:
        d2_grid, min_x, min_y, res, nx, ny = grid_info
        shifts = np.linspace(-0.06, 0.06, 7)
        sgx, sgy = np.meshgrid(shifts, shifts, indexing='ij')
        shift_lx = -0.12045 + sgx.ravel()
        shift_ly = -0.01705 + sgy.ravel()
        mx = model_grid[:, 0]
        my = model_grid[:, 1]
        for yw in yaws:
            yf = float(yw)
            c = math.cos(yf)
            s = math.sin(yf)
            tx_arr = cx_mean + c * shift_lx - s * shift_ly
            ty_arr = cy_mean + s * shift_lx + c * shift_ly
            rmx = c * mx - s * my
            rmy = s * mx + c * my
            wx = tx_arr[:, np.newaxis] + rmx[np.newaxis, :]
            wy = ty_arr[:, np.newaxis] + rmy[np.newaxis, :]
            ix = np.rint((wx - min_x) / res).astype(np.int64)
            iy = np.rint((wy - min_y) / res).astype(np.int64)
            inside = (ix >= 0) & (ix < nx) & (iy >= 0) & (iy < ny)
            ix_c = np.clip(ix, 0, nx - 1)
            iy_c = np.clip(iy, 0, ny - 1)
            vals = np.where(inside, d2_grid[ix_c, iy_c], cap_coarse)
            mean_vals = np.mean(vals, axis=1)
            best_j = int(np.argmin(mean_vals))
            coarse_list.append((float(mean_vals[best_j]), float(tx_arr[best_j]), float(ty_arr[best_j]), yf))
        coarse_list.sort(key=lambda item: item[0])
        top_grid = coarse_list[:24]
    else:
        top_grid = []
        for yw in yaws:
            yf = float(yw)
            c = math.cos(yf)
            s = math.sin(yf)
            tx0 = cx_mean - (c * 0.12045 - s * 0.01705)
            ty0 = cy_mean - (s * 0.12045 + c * 0.01705)
            top_grid.append((0.0, tx0, ty0, yf))

    scored = []
    for item in top_grid:
        tx0 = item[1]
        ty0 = item[2]
        yf = item[3]
        c = math.cos(yf)
        s = math.sin(yf)
        rx = c * xy_coarse[:, 0] + s * xy_coarse[:, 1]
        ry = -s * xy_coarse[:, 0] + c * xy_coarse[:, 1]
        x_lo = float(np.percentile(rx, 1))
        x_hi = float(np.percentile(rx, 99))
        y_lo = float(np.percentile(ry, 1))
        y_hi = float(np.percentile(ry, 99))
        bx_lx = 0.5 * (x_lo + x_hi) - 0.1
        bx_ly = 0.5 * (y_lo + y_hi) - 0.0375
        btx = c * bx_lx - s * bx_ly
        bty = s * bx_lx + c * bx_ly
        sc1 = score_l_pose(tx0, ty0, yf, xy_coarse, model_coarse, cap_coarse)
        sc2 = score_l_pose(btx, bty, yf, xy_coarse, model_coarse, cap_coarse)
        if sc2 < sc1:
            scored.append((sc2, btx, bty, yf))
        else:
            scored.append((sc1, tx0, ty0, yf))

    scored.sort(key=lambda item: item[0])
    chosen = []
    for cand in scored:
        keep = True
        for prev in chosen:
            dyaw = abs(norm_angle(cand[3] - prev[3]))
            dpos = math.hypot(cand[1] - prev[1], cand[2] - prev[2])
            if dyaw < 0.25 and dpos < 0.035:
                keep = False
                break
        if keep:
            chosen.append(cand)
            if len(chosen) >= 6:
                break

    best_tx = chosen[0][1]
    best_ty = chosen[0][2]
    best_yaw = chosen[0][3]
    best_score = 1e9
    for cand in chosen:
        rtx, rty, ryaw, rsc = refine_pose(
            cand[1], cand[2], cand[3], xy_fine, model_fine, 0.012, 0.06, 6, cap_coarse
        )
        if rsc < best_score:
            best_score = rsc
            best_tx = rtx
            best_ty = rty
            best_yaw = ryaw

    best_tx, best_ty, best_yaw, best_score = refine_pose(
        best_tx, best_ty, best_yaw, xy_fine, model_polish, 0.004, 0.02, 5, cap_polish
    )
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