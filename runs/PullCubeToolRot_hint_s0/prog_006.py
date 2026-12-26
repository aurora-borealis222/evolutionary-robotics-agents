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


def keep_largest_cluster_2d(pts, cell):
    if len(pts) < 20:
        return pts
    xy = pts[:, :2]
    min_x = float(np.min(xy[:, 0]))
    min_y = float(np.min(xy[:, 1]))
    ix = np.floor((xy[:, 0] - min_x) / cell).astype(np.int64)
    iy = np.floor((xy[:, 1] - min_y) / cell).astype(np.int64)
    grid = {}
    for idx in range(len(pts)):
        key = (int(ix[idx]), int(iy[idx]))
        if key in grid:
            grid[key].append(idx)
        else:
            grid[key] = [idx]
    visited = set()
    best_indices = []
    for key in grid:
        if key in visited:
            continue
        stack = [key]
        visited.add(key)
        comp = []
        while stack:
            cx, cy = stack.pop()
            comp.extend(grid[(cx, cy)])
            for ddx in (-1, 0, 1):
                for ddy in (-1, 0, 1):
                    if ddx == 0 and ddy == 0:
                        continue
                    nb = (cx + ddx, cy + ddy)
                    if nb in grid and nb not in visited:
                        visited.add(nb)
                        stack.append(nb)
        if len(comp) > len(best_indices):
            best_indices = comp
    if len(best_indices) >= 10:
        return pts[np.array(best_indices, dtype=np.int64)]
    return pts


def select_top_points(pts):
    z = pts[:, 2]
    z_lo = float(np.percentile(z, 2))
    z_hi = float(np.percentile(z, 99.5))
    if z_hi - z_lo <= 0.015:
        return pts, float(np.median(z))
    n_bins = max(4, int(math.ceil((z_hi - z_lo) / 0.004)))
    hist, edges = np.histogram(z, bins=n_bins, range=(z_lo, z_hi))
    max_cnt = int(np.max(hist))
    thresh = max(10, int(0.2 * max_cnt))
    top_center = None
    for b_idx in range(len(hist) - 1, -1, -1):
        if int(hist[b_idx]) >= thresh:
            top_center = 0.5 * (float(edges[b_idx]) + float(edges[b_idx + 1]))
            break
    if top_center is None:
        top_center = float(np.percentile(z, 95))
    band = (z >= top_center - 0.014) & (z <= top_center + 0.010)
    top_pts = pts[band]
    if len(top_pts) >= 20:
        return top_pts, float(np.median(top_pts[:, 2]))
    return pts, top_center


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


def obb_candidate_yaws(xy):
    thetas = np.linspace(-0.5 * math.pi, 0.5 * math.pi, 181, endpoint=False)
    best_area = 1e9
    best_theta = 0.0
    for th in thetas:
        t = float(th)
        c = math.cos(t)
        s = math.sin(t)
        rx = c * xy[:, 0] + s * xy[:, 1]
        ry = -s * xy[:, 0] + c * xy[:, 1]
        w = float(np.max(rx) - np.min(rx))
        h = float(np.max(ry) - np.min(ry))
        area = w * h
        if area < best_area:
            best_area = area
            best_theta = t
    return [norm_angle(best_theta + k * 0.5 * math.pi) for k in range(4)]


def insert_top_k(top_list, cand, k_max, min_xy, min_yaw):
    sc, tx, ty, yaw = cand
    if len(top_list) >= k_max and sc >= top_list[-1][0]:
        return
    for idx in range(len(top_list)):
        osc, otx, oty, oyaw = top_list[idx]
        dxy = math.hypot(tx - otx, ty - oty)
        dyaw = abs(norm_angle(yaw - oyaw))
        if dxy < min_xy and dyaw < min_yaw:
            if sc < osc:
                top_list[idx] = cand
                top_list.sort(key=lambda item: item[0])
            return
    top_list.append(cand)
    top_list.sort(key=lambda item: item[0])
    if len(top_list) > k_max:
        top_list.pop()


def refine_pose(init_tx, init_ty, init_yaw, xy_ds, model_xy, cap, step_xy, step_yaw, n_rounds):
    best_tx = init_tx
    best_ty = init_ty
    best_yaw = norm_angle(init_yaw)
    best_score = score_l_pose(best_tx, best_ty, best_yaw, xy_ds, model_xy, cap)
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
                        sc = score_l_pose(cur_tx + dx, cur_ty + dy, cur_yaw + dyaw, xy_ds, model_xy, cap)
                        if sc < best_score:
                            best_score = sc
                            best_tx = cur_tx + dx
                            best_ty = cur_ty + dy
                            best_yaw = cur_yaw + dyaw
                            improved = True
        step_xy *= 0.5
        step_yaw *= 0.5
    return best_score, best_tx, best_ty, norm_angle(best_yaw)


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
    pts = pts[np.abs(pts[:, 2] - med_z) < 0.06]
    if len(pts) < 10:
        return None
    pts = keep_largest_cluster_2d(pts, 0.025)
    if len(pts) < 10:
        return None

    use_pts, z_surf = select_top_points(pts)
    if z_surf > 0.035:
        tool_z = float(z_surf - 0.025)
    else:
        tool_z = 0.025

    xy = use_pts[:, :2]
    xy_coarse = voxel_downsample_2d(xy, 0.010)
    xy_fine = voxel_downsample_2d(xy, 0.006)
    model_coarse = make_l_model(12, 4, 4, 10)
    model_fine = make_l_model(21, 6, 6, 16)

    cx_mean = float(np.mean(xy_coarse[:, 0]))
    cy_mean = float(np.mean(xy_coarse[:, 1]))
    cx_med = float(np.median(xy_coarse[:, 0]))
    cy_med = float(np.median(xy_coarse[:, 1]))

    yaw_list = obb_candidate_yaws(xy_coarse)
    for yw in np.linspace(-math.pi, math.pi, 73, endpoint=False):
        yaw_list.append(float(yw))

    cap_coarse = 0.035 * 0.035
    top_coarse = []
    for yw in yaw_list:
        c = math.cos(yw)
        s = math.sin(yw)
        rx = c * xy_coarse[:, 0] + s * xy_coarse[:, 1]
        ry = -s * xy_coarse[:, 0] + c * xy_coarse[:, 1]
        x_lo1 = float(np.percentile(rx, 1.0))
        x_hi1 = float(np.percentile(rx, 99.0))
        y_lo1 = float(np.percentile(ry, 1.0))
        y_hi1 = float(np.percentile(ry, 99.0))
        x_lo3 = float(np.percentile(rx, 3.0))
        x_hi3 = float(np.percentile(rx, 97.0))
        y_lo3 = float(np.percentile(ry, 3.0))
        y_hi3 = float(np.percentile(ry, 97.0))
        raw_locs = [
            (0.5 * (x_lo1 + x_hi1) - 0.1, 0.5 * (y_lo1 + y_hi1) - 0.0375),
            (0.5 * (x_lo3 + x_hi3) - 0.1, 0.5 * (y_lo3 + y_hi3) - 0.0375),
            (c * cx_mean + s * cy_mean - 0.12045, -s * cx_mean + c * cy_mean - 0.01705),
            (c * cx_med + s * cy_med - 0.12045, -s * cx_med + c * cy_med - 0.01705),
            (x_hi1 - 0.2, y_hi1 - 0.1),
            (x_hi1 - 0.2, y_lo1 + 0.025),
        ]
        uniq_locs = []
        for lx0, ly0 in raw_locs:
            duplicate = False
            for ux0, uy0 in uniq_locs:
                if math.hypot(lx0 - ux0, ly0 - uy0) < 0.008:
                    duplicate = True
                    break
            if not duplicate:
                uniq_locs.append((lx0, ly0))
        for lx0, ly0 in uniq_locs:
            tx = c * lx0 - s * ly0
            ty = s * lx0 + c * ly0
            sc = score_l_pose(tx, ty, yw, xy_coarse, model_coarse, cap_coarse)
            insert_top_k(top_coarse, (sc, tx, ty, yw), 8, 0.025, 0.12)

    if not top_coarse:
        return None

    top_mid = []
    for sc0, tx0, ty0, yaw0 in top_coarse:
        sc1, tx1, ty1, yaw1 = refine_pose(tx0, ty0, yaw0, xy_coarse, model_coarse, cap_coarse, 0.008, 0.04, 3)
        insert_top_k(top_mid, (sc1, tx1, ty1, yaw1), 3, 0.02, 0.10)

    best_score = 1e9
    best_tx = top_mid[0][1]
    best_ty = top_mid[0][2]
    best_yaw = top_mid[0][3]
    cap_fine = 0.020 * 0.020
    for sc1, tx1, ty1, yaw1 in top_mid:
        sc2, tx2, ty2, yaw2 = refine_pose(tx1, ty1, yaw1, xy_fine, model_fine, cap_fine, 0.006, 0.03, 7)
        if sc2 < best_score:
            best_score = sc2
            best_tx = tx2
            best_ty = ty2
            best_yaw = yaw2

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
        ctx['tool_xyz'] = np.asarray(tool_xyz, dtype=float)
    if tool_yaw is not None:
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