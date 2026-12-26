def wrap_angle(angle):
    return math.atan2(math.sin(angle), math.cos(angle))


def voxel_downsample_2d(pts_xy, cell):
    if len(pts_xy) == 0:
        return pts_xy
    keys = np.floor(pts_xy / cell).astype(int)
    min_k = keys.min(axis=0)
    shifted = keys - min_k
    stride = int(shifted[:, 1].max()) + 1
    flat = shifted[:, 0] * stride + shifted[:, 1]
    order = np.argsort(flat)
    flat_sorted = flat[order]
    keep = np.empty(len(flat_sorted), dtype=bool)
    keep[0] = True
    keep[1:] = flat_sorted[1:] != flat_sorted[:-1]
    return pts_xy[order[keep]]


def build_tool_model_points():
    hx = np.linspace(0.006, 0.194, 15)
    hy = np.linspace(-0.019, 0.019, 4)
    gx1, gy1 = np.meshgrid(hx, hy)
    handle_pts = np.column_stack([gx1.ravel(), gy1.ravel()])

    kx = np.linspace(0.156, 0.194, 4)
    ky = np.linspace(0.031, 0.094, 6)
    gx2, gy2 = np.meshgrid(kx, ky)
    hook_pts = np.column_stack([gx2.ravel(), gy2.ravel()])

    return np.vstack([handle_pts, hook_pts])


def tool_fit_cost(ox, oy, yaw, pts_xy, model_pts):
    c = math.cos(yaw)
    s = math.sin(yaw)
    dx = pts_xy[:, 0] - ox
    dy = pts_xy[:, 1] - oy
    tx = c * dx + s * dy
    ty = -s * dx + c * dy

    dx1 = np.maximum(np.maximum(0.0 - tx, tx - 0.20), 0.0)
    dy1 = np.maximum(np.maximum(-0.025 - ty, ty - 0.025), 0.0)
    d1 = dx1 * dx1 + dy1 * dy1

    dx2 = np.maximum(np.maximum(0.15 - tx, tx - 0.20), 0.0)
    dy2 = np.maximum(np.maximum(0.0 - ty, ty - 0.10), 0.0)
    d2 = dx2 * dx2 + dy2 * dy2

    clip_sq = 0.03 * 0.03
    d_sq = np.minimum(d1, d2)
    cost_d2m = float(np.mean(np.minimum(d_sq, clip_sq)))

    tool_pts = np.column_stack([tx, ty])
    diff = model_pts[:, None, :] - tool_pts[None, :, :]
    dist_mat = diff[:, :, 0] * diff[:, :, 0] + diff[:, :, 1] * diff[:, :, 1]
    cost_m2d = float(np.mean(np.minimum(np.min(dist_mat, axis=1), clip_sq)))

    return cost_d2m + cost_m2d


def bbox_origin_for_yaw(pts_xy, yaw):
    c = math.cos(yaw)
    s = math.sin(yaw)
    rx = c * pts_xy[:, 0] + s * pts_xy[:, 1]
    ry = -s * pts_xy[:, 0] + c * pts_xy[:, 1]
    rx_c = 0.5 * (float(np.percentile(rx, 1.0)) + float(np.percentile(rx, 99.0))) - 0.10
    ry_c = 0.5 * (float(np.percentile(ry, 1.0)) + float(np.percentile(ry, 99.0))) - 0.0375
    ox = c * rx_c - s * ry_c
    oy = s * rx_c + c * ry_c
    return ox, oy


def refine_tool_pose(ox, oy, yaw, pts_xy, model_pts):
    best_ox = ox
    best_oy = oy
    best_yaw = yaw
    best_cost = tool_fit_cost(best_ox, best_oy, best_yaw, pts_xy, model_pts)

    step_xy = 0.008
    step_yaw = 0.045
    for level in range(6):
        improved = True
        iters = 0
        while improved and iters < 6:
            improved = False
            iters += 1
            cand_ox = best_ox
            cand_oy = best_oy
            cand_yaw = best_yaw
            cand_cost = best_cost
            for dox in (-step_xy, 0.0, step_xy):
                for doy in (-step_xy, 0.0, step_xy):
                    for dyaw in (-step_yaw, 0.0, step_yaw):
                        if dox == 0.0 and doy == 0.0 and dyaw == 0.0:
                            continue
                        nox = best_ox + dox
                        noy = best_oy + doy
                        nyaw = wrap_angle(best_yaw + dyaw)
                        ncost = tool_fit_cost(nox, noy, nyaw, pts_xy, model_pts)
                        if ncost < cand_cost:
                            cand_cost = ncost
                            cand_ox = nox
                            cand_oy = noy
                            cand_yaw = nyaw
                            improved = True
            best_ox = cand_ox
            best_oy = cand_oy
            best_yaw = cand_yaw
            best_cost = cand_cost
        step_xy *= 0.55
        step_yaw *= 0.55

    return best_ox, best_oy, best_yaw, best_cost


def fit_tool_from_points(pts):
    pts_arr = np.asarray(pts, dtype=float)
    z_top = float(np.percentile(pts_arr[:, 2], 95.0))
    top_mask = (pts_arr[:, 2] >= z_top - 0.012) & (pts_arr[:, 2] <= z_top + 0.015)
    if int(np.sum(top_mask)) >= 30:
        pts_xy = pts_arr[top_mask, :2]
    else:
        pts_xy = pts_arr[:, :2]

    if len(pts_xy) > 220:
        down = voxel_downsample_2d(pts_xy, 0.007)
        if len(down) >= 25:
            pts_xy = down
    if len(pts_xy) > 260:
        idx = np.linspace(0, len(pts_xy) - 1, 260).astype(int)
        pts_xy = pts_xy[idx]

    model_pts = build_tool_model_points()
    coarse_yaws = np.linspace(-math.pi, math.pi, 72, endpoint=False)
    scored = []
    for y_val in coarse_yaws:
        yaw = float(y_val)
        ox, oy = bbox_origin_for_yaw(pts_xy, yaw)
        cost = tool_fit_cost(ox, oy, yaw, pts_xy, model_pts)
        scored.append((cost, ox, oy, yaw))
    scored.sort(key=lambda item: item[0])

    seeds = []
    for item in scored:
        yaw_cand = item[3]
        too_close = False
        for existing in seeds:
            if abs(wrap_angle(yaw_cand - existing[3])) < 0.25:
                too_close = True
                break
        if not too_close:
            seeds.append(item)
        if len(seeds) >= 4:
            break

    best_cost = float('inf')
    best_ox = seeds[0][1]
    best_oy = seeds[0][2]
    best_yaw = seeds[0][3]
    for item in seeds:
        ox, oy, yaw, cost = refine_tool_pose(item[1], item[2], item[3], pts_xy, model_pts)
        if cost < best_cost:
            best_cost = cost
            best_ox = ox
            best_oy = oy
            best_yaw = yaw

    return np.array([best_ox, best_oy, 0.025], dtype=float), wrap_angle(best_yaw)


def compute_hook_tcp(cube_xy, grasp_x, hook_tx, hook_ty, hook_yaw):
    dx = hook_tx - grasp_x
    dy = hook_ty
    c = math.cos(hook_yaw)
    s = math.sin(hook_yaw)
    tcp_x = float(cube_xy[0]) - (c * dx - s * dy)
    tcp_y = float(cube_xy[1]) - (s * dx + c * dy)
    return np.array([tcp_x, tcp_y], dtype=float)


def move_to_hook_pose(robot, cube_xy, grasp_x, lift_z, z_hook, curr_xy, candidates, base_xy):
    vec = cube_xy - base_xy
    cube_dist = float(np.linalg.norm(vec))
    dir_vec = vec / max(cube_dist, 1e-6)
    pull_yaw = math.atan2(float(dir_vec[1]), float(dir_vec[0]))

    for hook_tx, hook_ty, alpha in candidates:
        hook_yaw = wrap_angle(pull_yaw + alpha)
        tcp_xy = compute_hook_tcp(cube_xy, grasp_x, hook_tx, hook_ty, hook_yaw)
        hover_used = None
        robot.move([float(curr_xy[0]), float(curr_xy[1]), float(lift_z)], hook_yaw)
        for z_hover in (lift_z, 0.11, 0.09):
            if robot.move([float(tcp_xy[0]), float(tcp_xy[1]), float(z_hover)], hook_yaw):
                hover_used = z_hover
                break
        if hover_used is None:
            continue

        z_used = None
        for zh in (z_hook, z_hook + 0.004, z_hook - 0.003):
            if robot.move([float(tcp_xy[0]), float(tcp_xy[1]), float(zh)], hook_yaw):
                z_used = zh
                break
        if z_used is not None:
            clear_x = max(0.0, math.cos(alpha) * (0.15 - hook_tx) - 0.02)
            return {
                'tcp_xy': tcp_xy,
                'hook_yaw': hook_yaw,
                'hook_z': z_used,
                'pull_dir': dir_vec,
                'pull_yaw': pull_yaw,
                'clear_x': clear_x,
            }
        robot.move([float(curr_xy[0]), float(curr_xy[1]), float(lift_z)], hook_yaw)

    return None


def perceive(robot, ctx):
    pts = robot.color_points('red')
    if pts is not None and len(pts) >= 15:
        tool_xyz, tool_yaw = fit_tool_from_points(pts)
    else:
        red_res = robot.find_color('red')
        if red_res is None:
            raise RuntimeError('Red tool not found')
        tool_xyz = np.array([float(red_res[0][0]), float(red_res[0][1]), 0.025], dtype=float)
        tool_yaw = wrap_angle(float(red_res[1]))

    cube_res = robot.find_color('blue')
    if cube_res is None:
        raise RuntimeError('Blue cube not found')
    cube_xyz = np.array(cube_res[0], dtype=float)

    ctx['tool_xyz'] = tool_xyz
    ctx['tool_yaw'] = float(tool_yaw)
    ctx['cube_xyz'] = cube_xyz


def grasp_tool(robot, ctx):
    tool_xyz = np.asarray(ctx['tool_xyz'], dtype=float)
    tool_yaw = float(ctx['tool_yaw'])

    grasp_x = 0.035
    gx = float(tool_xyz[0] + math.cos(tool_yaw) * grasp_x)
    gy = float(tool_xyz[1] + math.sin(tool_yaw) * grasp_x)
    grasp_z = 0.028
    hover_z = 0.14

    robot.open()
    hover_ok = False
    for zh in (hover_z, 0.12, 0.10):
        if robot.move([gx, gy, zh], tool_yaw):
            hover_z = zh
            hover_ok = True
            break
    if not hover_ok:
        raise RuntimeError('Failed to move above tool grasp point')

    used_grasp_z = grasp_z
    grasp_ok = False
    for zg in (grasp_z, 0.025, 0.032):
        if robot.move([gx, gy, zg], tool_yaw):
            used_grasp_z = zg
            grasp_ok = True
            break
    if not grasp_ok:
        raise RuntimeError('Failed to descend to tool grasp point')

    robot.close()

    lift_z = hover_z
    for zl in (0.14, 0.12, 0.10):
        if robot.move([gx, gy, zl], tool_yaw):
            lift_z = zl
            break

    ctx['grasp_x'] = grasp_x
    ctx['grasp_z'] = used_grasp_z
    ctx['grasp_xy'] = np.array([gx, gy], dtype=float)
    ctx['lift_z'] = lift_z


def hook(robot, ctx):
    cube_xyz = np.asarray(ctx['cube_xyz'], dtype=float)
    cube_xy = cube_xyz[:2]
    grasp_x = float(ctx.get('grasp_x', 0.035))
    grasp_z = float(ctx.get('grasp_z', 0.028))
    lift_z = float(ctx.get('lift_z', 0.14))
    curr_xy = np.asarray(ctx.get('grasp_xy', ctx['tool_xyz'][:2]), dtype=float)
    base_xy = np.array([-0.615, 0.0], dtype=float)
    z_hook = grasp_z + 0.003

    candidates = [
        (0.105, 0.065, 0.06),
        (0.112, 0.065, 0.05),
        (0.118, 0.065, 0.03),
        (0.123, 0.065, 0.00),
        (0.126, 0.062, 0.00),
    ]

    info = move_to_hook_pose(robot, cube_xy, grasp_x, lift_z, z_hook, curr_xy, candidates, base_xy)
    if info is None:
        raise RuntimeError('Failed to position hook behind cube')

    ctx['hook_tcp_xy'] = info['tcp_xy']
    ctx['hook_yaw'] = info['hook_yaw']
    ctx['hook_z'] = info['hook_z']
    ctx['pull_dir'] = info['pull_dir']
    ctx['pull_yaw'] = info['pull_yaw']
    ctx['clear_x'] = info['clear_x']


def pull_along_dir(robot, start_xy, pull_dir, hook_z, hook_yaw, pull_dist):
    step_size = 0.035
    num_steps = max(2, int(math.ceil(pull_dist / step_size)))
    last_xy = start_xy.copy()
    for step in range(1, num_steps + 1):
        frac = float(step) / float(num_steps)
        wp_xy = start_xy - pull_dir * (pull_dist * frac)
        moved = False
        for z_try in (hook_z, hook_z + 0.004, hook_z + 0.008):
            if robot.move([float(wp_xy[0]), float(wp_xy[1]), float(z_try)], hook_yaw):
                last_xy = wp_xy
                moved = True
                break
        if not moved:
            break
    return last_xy


def pull(robot, ctx):
    base_xy = np.array([-0.615, 0.0], dtype=float)
    target_dist = 0.45

    hook_tcp_xy = np.asarray(ctx['hook_tcp_xy'], dtype=float)
    hook_yaw = float(ctx['hook_yaw'])
    hook_z = float(ctx['hook_z'])
    pull_dir = np.asarray(ctx['pull_dir'], dtype=float)
    clear_x = float(ctx.get('clear_x', 0.02))
    cube_xy = np.asarray(ctx['cube_xyz'][:2], dtype=float)

    cube_dist = float(np.linalg.norm(cube_xy - base_xy))
    pull_dist = max(0.05, (cube_dist - target_dist) + clear_x)

    last_xy = pull_along_dir(robot, hook_tcp_xy, pull_dir, hook_z, hook_yaw, pull_dist)
    robot.move([float(last_xy[0]), float(last_xy[1]), 0.12], hook_yaw)

    cube_res = robot.find_color('blue')
    if cube_res is not None:
        new_cube_xyz = np.array(cube_res[0], dtype=float)
        ctx['cube_xyz'] = new_cube_xyz
        new_dist = float(np.linalg.norm(new_cube_xyz[:2] - base_xy))
        if new_dist >= 0.56:
            grasp_x = float(ctx.get('grasp_x', 0.035))
            retry_candidates = [
                (0.105, 0.058, 0.08),
                (0.114, 0.060, 0.06),
                (0.122, 0.062, 0.02),
                (0.126, 0.062, 0.00),
            ]
            info = move_to_hook_pose(
                robot,
                new_cube_xyz[:2],
                grasp_x,
                0.12,
                hook_z,
                last_xy,
                retry_candidates,
                base_xy,
            )
            if info is not None:
                retry_pull_dist = max(0.05, (new_dist - 0.44) + info['clear_x'])
                end_xy = pull_along_dir(
                    robot,
                    info['tcp_xy'],
                    info['pull_dir'],
                    info['hook_z'],
                    info['hook_yaw'],
                    retry_pull_dist,
                )
                robot.move([float(end_xy[0]), float(end_xy[1]), 0.12], info['hook_yaw'])
                after_res = robot.find_color('blue')
                if after_res is not None:
                    ctx['cube_xyz'] = np.array(after_res[0], dtype=float)