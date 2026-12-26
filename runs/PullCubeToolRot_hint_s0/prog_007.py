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


def centroid_to_origin(cx, cy, yaw):
    c = math.cos(yaw)
    s = math.sin(yaw)
    tx = cx - (c * 0.12045 - s * 0.01705)
    ty = cy - (s * 0.12045 + c * 0.01705)
    return tx, ty


def score_l_pose_centroid(cx, cy, yaw, xy_ds, model_xy, w_out, w_m2p, cap_out, cap_m2p):
    c = math.cos(yaw)
    s = math.sin(yaw)
    tx = cx - (c * 0.12045 - s * 0.01705)
    ty = cy - (s * 0.12045 + c * 0.01705)
    dx = xy_ds[:, 0] - tx
    dy = xy_ds[:, 1] - ty
    lx = c * dx + s * dy
    ly = -s * dx + c * dy
    d_out_sq = np.minimum(dist_to_l_sq(lx, ly), cap_out)
    diff_x = model_xy[:, 0:1] - lx[np.newaxis, :]
    diff_y = model_xy[:, 1:2] - ly[np.newaxis, :]
    d_m2p_sq = np.minimum(np.min(diff_x * diff_x + diff_y * diff_y, axis=1), cap_m2p)
    return float(w_out * np.mean(d_out_sq) + w_m2p * np.mean(d_m2p_sq))


def refine_pose_centroid(cx, cy, yaw, xy_ds, model_xy, step_xy, step_yaw, n_rounds, w_out, w_m2p, cap_out, cap_m2p):
    best_cx = cx
    best_cy = cy
    best_yaw = yaw
    best_score = score_l_pose_centroid(best_cx, best_cy, best_yaw, xy_ds, model_xy, w_out, w_m2p, cap_out, cap_m2p)
    for round_idx in range(n_rounds):
        improved = True
        tries = 0
        while improved and tries < 4:
            improved = False
            tries += 1
            cur_cx = best_cx
            cur_cy = best_cy
            cur_yaw = best_yaw
            for dx in (-step_xy, 0.0, step_xy):
                for dy in (-step_xy, 0.0, step_xy):
                    for dyaw in (-step_yaw, 0.0, step_yaw):
                        if dx == 0.0 and dy == 0.0 and dyaw == 0.0:
                            continue
                        sc = score_l_pose_centroid(
                            cur_cx + dx, cur_cy + dy, cur_yaw + dyaw,
                            xy_ds, model_xy, w_out, w_m2p, cap_out, cap_m2p
                        )
                        if sc < best_score:
                            best_score = sc
                            best_cx = cur_cx + dx
                            best_cy = cur_cy + dy
                            best_yaw = cur_yaw + dyaw
                            improved = True
        step_xy *= 0.5
        step_yaw *= 0.5
    return best_score, best_cx, best_cy, norm_angle(best_yaw)


def extract_top_points(pts):
    finite = np.all(np.isfinite(pts), axis=1)
    pts = pts[finite]
    if len(pts) < 10:
        return None, None
    med_xy = np.median(pts[:, :2], axis=0)
    r_xy = np.linalg.norm(pts[:, :2] - med_xy, axis=1)
    pts = pts[r_xy < 0.35]
    if len(pts) < 10:
        return None, None
    med_xy2 = np.median(pts[:, :2], axis=0)
    tight_pts = pts[np.linalg.norm(pts[:, :2] - med_xy2, axis=1) < 0.22]
    if len(tight_pts) >= 15:
        pts = tight_pts
    med_z = float(np.median(pts[:, 2]))
    pts = pts[np.abs(pts[:, 2] - med_z) < 0.05]
    if len(pts) < 10:
        return None, None

    zs = pts[:, 2]
    z_min = float(np.min(zs))
    z_max = float(np.max(zs))
    if z_max - z_min < 0.004:
        return pts, float(np.median(zs) - 0.025)

    z_cut = max(z_min + 0.5 * (z_max - z_min), float(np.percentile(zs, 90)) - 0.025)
    upper_z = zs[zs >= z_cut]
    if len(upper_z) >= 15:
        u_min = float(np.min(upper_z))
        u_max = float(np.max(upper_z))
        n_bins = max(1, int(math.ceil((u_max - u_min) / 0.002)))
        counts, edges = np.histogram(upper_z, bins=n_bins)
        peak_idx = int(np.argmax(counts))
        z_peak = 0.5 * float(edges[peak_idx] + edges[peak_idx + 1])
        top_tight = pts[np.abs(zs - z_peak) <= 0.008]
        if len(top_tight) >= 25:
            return top_tight, float(np.median(top_tight[:, 2]) - 0.025)

    z_hi = float(np.percentile(zs, 95))
    top_band = pts[zs >= z_hi - 0.015]
    if len(top_band) >= 15:
        return top_band, float(np.median(top_band[:, 2]) - 0.025)
    return pts, float(np.median(zs) - 0.025)


def fit_tool_pose(pts):
    use_pts, tool_z = extract_top_points(pts)
    if use_pts is None:
        return None

    xy = use_pts[:, :2]
    xy_coarse = voxel_downsample_2d(xy, 0.012)
    xy_fine = voxel_downsample_2d(xy, 0.007)
    xy_ultra = voxel_downsample_2d(xy, 0.005)
    model_coarse = make_l_model(10, 4, 4, 9)
    model_fine = make_l_model(15, 5, 5, 12)
    model_ultra = make_l_model(21, 7, 7, 18)

    cap_out_c = 0.035 * 0.035
    cap_m2p_c = 0.03 * 0.03
    cap_out_f = 0.03 * 0.03
    cap_m2p_f = 0.025 * 0.025
    w_out = 1.2
    w_m2p = 0.8

    cx_mean = float(np.mean(xy_coarse[:, 0]))
    cy_mean = float(np.mean(xy_coarse[:, 1]))

    coarse_results = []
    for yaw in np.linspace(-math.pi, math.pi, 120, endpoint=False):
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
            (x_hi - 0.2, y_hi - 0.1),
            (x_hi - 0.2, y_lo + 0.025),
        ]
        best_loc_sc = 1e9
        best_loc_cx = cx_mean
        best_loc_cy = cy_mean
        for lx0, ly0 in loc_candidates:
            lxc = lx0 + 0.12045
            lyc = ly0 + 0.01705
            cand_cx = c * lxc - s * lyc
            cand_cy = s * lxc + c * lyc
            sc = score_l_pose_centroid(cand_cx, cand_cy, yw, xy_coarse, model_coarse, w_out, w_m2p, cap_out_c, cap_m2p_c)
            if sc < best_loc_sc:
                best_loc_sc = sc
                best_loc_cx = cand_cx
                best_loc_cy = cand_cy
        coarse_results.append((best_loc_sc, best_loc_cx, best_loc_cy, yw))

    coarse_results.sort(key=lambda item: item[0])
    seeds = []
    for item in coarse_results:
        sc, scx, scy, syw = item
        distinct = True
        for prev in seeds:
            dyaw = abs(norm_angle(syw - prev[3]))
            dpos = math.hypot(scx - prev[1], scy - prev[2])
            if dyaw < 0.25 and dpos < 0.04:
                distinct = False
                break
        if distinct:
            seeds.append(item)
            if len(seeds) >= 6:
                break

    best_score = 1e9
    best_cx = cx_mean
    best_cy = cy_mean
    best_yaw = 0.0
    for item in seeds:
        sc, rcx, rcy, ryw = refine_pose_centroid(
            item[1], item[2], item[3], xy_fine, model_fine,
            0.010, 0.055, 5, w_out, w_m2p, cap_out_f, cap_m2p_f
        )
        if sc < best_score:
            best_score = sc
            best_cx = rcx
            best_cy = rcy
            best_yaw = ryw

    best_score, best_cx, best_cy, best_yaw = refine_pose_centroid(
        best_cx, best_cy, best_yaw, xy_ultra, model_ultra,
        0.004, 0.02, 6, w_out, w_m2p, 0.025 * 0.025, 0.02 * 0.02
    )

    best_tx, best_ty = centroid_to_origin(best_cx, best_cy, best_yaw)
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

    if tool_xyz is not None:
        ctx['tool_xyz'] = tool_xyz
        ctx['tool_yaw'] = float(tool_yaw)
    ctx['base_xy'] = np.array([-0.615, 0.0], dtype=float)
    ctx['grasp_x_local'] = 0.04


def grasp_tool(robot, ctx):
    if 'tool_xyz' not in ctx or 'tool_yaw' not in ctx:
        return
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
    if 'cube_xyz' not in ctx:
        return False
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