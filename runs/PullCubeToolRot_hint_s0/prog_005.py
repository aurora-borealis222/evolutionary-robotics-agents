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


def score_l_pose(tx, ty, yaw, xy_ds, model_xy, cap_dist):
    c = math.cos(yaw)
    s = math.sin(yaw)
    dx = xy_ds[:, 0] - tx
    dy = xy_ds[:, 1] - ty
    lx = c * dx + s * dy
    ly = -s * dx + c * dy
    cap = cap_dist * cap_dist
    d_out_sq = np.minimum(dist_to_l_sq(lx, ly), cap)
    diff_x = model_xy[:, 0:1] - lx[np.newaxis, :]
    diff_y = model_xy[:, 1:2] - ly[np.newaxis, :]
    d_m2p_sq = np.minimum(np.min(diff_x * diff_x + diff_y * diff_y, axis=1), cap)
    return float(np.mean(d_out_sq) + np.mean(d_m2p_sq))


def refine_centroid_pose(cx, cy, yaw, xy_ds, model_xy, cap_dist, step_xy, step_yaw, n_rounds):
    tx, ty = origin_from_centroid(cx, cy, yaw)
    best_sc = score_l_pose(tx, ty, yaw, xy_ds, model_xy, cap_dist)
    best_cx, best_cy, best_yaw = cx, cy, yaw
    s_xy = step_xy
    s_yaw = step_yaw
    for r_idx in range(n_rounds):
        for try_idx in range(4):
            improved = False
            for dcx in (-s_xy, s_xy):
                tx_t, ty_t = origin_from_centroid(best_cx + dcx, best_cy, best_yaw)
                sc = score_l_pose(tx_t, ty_t, best_yaw, xy_ds, model_xy, cap_dist)
                if sc < best_sc:
                    best_sc = sc
                    best_cx = best_cx + dcx
                    improved = True
            for dcy in (-s_xy, s_xy):
                tx_t, ty_t = origin_from_centroid(best_cx, best_cy + dcy, best_yaw)
                sc = score_l_pose(tx_t, ty_t, best_yaw, xy_ds, model_xy, cap_dist)
                if sc < best_sc:
                    best_sc = sc
                    best_cy = best_cy + dcy
                    improved = True
            for dyaw in (-s_yaw, s_yaw):
                nyaw = norm_angle(best_yaw + dyaw)
                tx_t, ty_t = origin_from_centroid(best_cx, best_cy, nyaw)
                sc = score_l_pose(tx_t, ty_t, nyaw, xy_ds, model_xy, cap_dist)
                if sc < best_sc:
                    best_sc = sc
                    best_yaw = nyaw
                    improved = True
            if not improved:
                break
        s_xy *= 0.5
        s_yaw *= 0.5
    return best_sc, best_cx, best_cy, best_yaw


def fit_tool_pose(pts):
    finite = np.all(np.isfinite(pts), axis=1)
    pts = pts[finite]
    if len(pts) < 10:
        return None

    med_z = float(np.median(pts[:, 2]))
    pts = pts[np.abs(pts[:, 2] - med_z) < 0.08]
    if len(pts) < 10:
        return None

    med_xy = np.median(pts[:, :2], axis=0)
    r_xy = np.linalg.norm(pts[:, :2] - med_xy, axis=1)
    in_rad = pts[r_xy < 0.28]
    if len(in_rad) >= 10:
        pts = in_rad
    else:
        in_rad = pts[r_xy < 0.40]
        if len(in_rad) < 10:
            return None
        pts = in_rad

    z_top = float(np.percentile(pts[:, 2], 95))
    body_pts = pts[(pts[:, 2] >= z_top - 0.055) & (pts[:, 2] <= z_top + 0.015)]
    if len(body_pts) >= 10:
        pts = body_pts

    top_pts = pts[(pts[:, 2] >= z_top - 0.015) & (pts[:, 2] <= z_top + 0.012)]
    use_pts = pts
    if len(top_pts) >= 40:
        span_all = float(np.linalg.norm(
            np.percentile(pts[:, :2], 98, axis=0) - np.percentile(pts[:, :2], 2, axis=0)
        ))
        span_top = float(np.linalg.norm(
            np.percentile(top_pts[:, :2], 98, axis=0) - np.percentile(top_pts[:, :2], 2, axis=0)
        ))
        if span_all > 1e-6 and span_top >= 0.85 * span_all:
            use_pts = top_pts

    xy = use_pts[:, :2]
    xy_coarse = voxel_downsample_2d(xy, 0.010)
    xy_fine = voxel_downsample_2d(xy, 0.006)
    model_coarse = make_l_model(13, 4, 4, 10)
    model_fine = make_l_model(17, 5, 5, 13)

    cx_mean = float(np.mean(xy_coarse[:, 0]))
    cy_mean = float(np.mean(xy_coarse[:, 1]))
    cx_med = float(np.median(xy_coarse[:, 0]))
    cy_med = float(np.median(xy_coarse[:, 1]))

    yaw_results = []
    for yaw in np.linspace(-1.35, 1.35, 91):
        yw = float(yaw)
        c = math.cos(yw)
        s = math.sin(yw)
        rx = c * xy_coarse[:, 0] + s * xy_coarse[:, 1]
        ry = -s * xy_coarse[:, 0] + c * xy_coarse[:, 1]
        x_lo = float(np.percentile(rx, 1))
        x_hi = float(np.percentile(rx, 99))
        y_lo = float(np.percentile(ry, 1))
        y_hi = float(np.percentile(ry, 99))
        rx_mean = c * cx_mean + s * cy_mean
        ry_mean = -s * cx_mean + c * cy_mean
        rx_med = c * cx_med + s * cy_med
        ry_med = -s * cx_med + c * cy_med
        loc_candidates = [
            (0.5 * (x_lo + x_hi) - 0.1, 0.5 * (y_lo + y_hi) - 0.0375),
            (rx_mean - 0.1204545, ry_mean - 0.0170455),
            (rx_med - 0.1204545, ry_med - 0.0170455),
            (x_hi - 0.2, y_lo + 0.025),
            (x_hi - 0.2, y_hi - 0.1),
            (x_lo, y_lo + 0.025),
        ]
        best_y_sc = 1e9
        best_y_tx = 0.0
        best_y_ty = 0.0
        for lx0, ly0 in loc_candidates:
            tx = c * lx0 - s * ly0
            ty = s * lx0 + c * ly0
            sc = score_l_pose(tx, ty, yw, xy_coarse, model_coarse, 0.05)
            if sc < best_y_sc:
                best_y_sc = sc
                best_y_tx = tx
                best_y_ty = ty
        best_y_cx, best_y_cy = centroid_from_origin(best_y_tx, best_y_ty, yw)
        yaw_results.append((best_y_sc, best_y_cx, best_y_cy, yw))

    yaw_results.sort(key=lambda item: item[0])
    seeds = []
    for item in yaw_results:
        if all(abs(norm_angle(item[3] - s_item[3])) >= 0.15 for s_item in seeds):
            seeds.append(item)
            if len(seeds) >= 4:
                break

    best_sc = 1e9
    best_cx = seeds[0][1]
    best_cy = seeds[0][2]
    best_yaw = seeds[0][3]
    for s_item in seeds:
        sc, cx, cy, yw = refine_centroid_pose(
            s_item[1], s_item[2], s_item[3],
            xy_fine, model_fine, 0.035, 0.008, 0.04, 6
        )
        if sc < best_sc:
            best_sc = sc
            best_cx, best_cy, best_yaw = cx, cy, yw

    best_sc, best_cx, best_cy, best_yaw = refine_centroid_pose(
        best_cx, best_cy, best_yaw,
        xy_fine, model_fine, 0.020, 0.004, 0.02, 6
    )

    best_tx, best_ty = origin_from_centroid(best_cx, best_cy, best_yaw)
    c = math.cos(best_yaw)
    s = math.sin(best_yaw)
    dx = pts[:, 0] - best_tx
    dy = pts[:, 1] - best_ty
    lx = c * dx + s * dy
    ly = -s * dx + c * dy
    in_mask = dist_to_l_sq(lx, ly) < (0.015 * 0.015)
    z_src = pts[in_mask, 2] if int(np.sum(in_mask)) >= 10 else pts[:, 2]
    zt = float(np.percentile(z_src, 95))
    z_slice = z_src[(z_src >= zt - 0.015) & (z_src <= zt + 0.012)]
    if len(z_slice) >= 5:
        tool_z = float(np.median(z_slice) - 0.025)
    else:
        tool_z = float(zt - 0.025)

    return np.array([best_tx, best_ty, tool_z], dtype=float), norm_angle(best_yaw)


def perceive(robot, ctx):
    cube_res = robot.find_color('blue')
    if cube_res is not None:
        ctx['cube_xyz'] = np.array(cube_res[0], dtype=float)
        ctx['cube_yaw'] = float(cube_res[1])
    else:
        b_raw = robot.color_points('blue')
        if b_raw is not None:
            b_pts = np.asarray(b_raw, dtype=float)
            if b_pts.ndim == 2 and b_pts.shape[1] >= 3 and len(b_pts) > 0:
                b_pts = b_pts[np.all(np.isfinite(b_pts[:, :3]), axis=1), :3]
                if len(b_pts) > 0:
                    ctx['cube_xyz'] = np.array([
                        float(np.median(b_pts[:, 0])),
                        float(np.median(b_pts[:, 1])),
                        float(np.percentile(b_pts[:, 2], 95) - 0.02),
                    ], dtype=float)
                    ctx['cube_yaw'] = 0.0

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
            ox = float(r_xyz[0]) - (c * 0.1204545 - s * 0.0170455)
            oy = float(r_xyz[1]) - (s * 0.1204545 + c * 0.0170455)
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