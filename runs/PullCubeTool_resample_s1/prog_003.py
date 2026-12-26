def estimate_tool_origin(pts):
    arr = np.asarray(pts, dtype=float)
    if arr.ndim != 2 or arr.shape[0] < 5 or arr.shape[1] < 3:
        return None
    arr = arr[np.all(np.isfinite(arr[:, :3]), axis=1), :3]
    if arr.shape[0] < 5:
        return None

    z_hi = float(np.percentile(arr[:, 2], 98))
    z_cap = arr[arr[:, 2] >= z_hi - 0.005, 2]
    z_surface = float(np.median(z_cap)) if len(z_cap) > 0 else z_hi
    z0 = z_surface - 0.025

    top_pts = arr[arr[:, 2] >= z_surface - 0.012]
    if top_pts.shape[0] < 15:
        top_pts = arr

    x_p1 = float(np.percentile(top_pts[:, 0], 1))
    x_p99 = float(np.percentile(top_pts[:, 0], 99))
    x_min_est = x_p1 - 0.0025
    x_max_est = x_p99 + 0.00125
    x_span = x_max_est - x_min_est
    if 0.17 <= x_span <= 0.23:
        x0 = 0.5 * (x_min_est + (x_max_est - 0.20))
    else:
        x0 = x_min_est

    handle_pts = top_pts[top_pts[:, 0] < x0 + 0.13]
    if handle_pts.shape[0] >= 10:
        y_h_p1 = float(np.percentile(handle_pts[:, 1], 1))
        y_h_p99 = float(np.percentile(handle_pts[:, 1], 99))
        y0_handle = 0.5 * (y_h_p1 + y_h_p99)
    else:
        y0_handle = None

    y_p1 = float(np.percentile(top_pts[:, 1], 1))
    y_p99 = float(np.percentile(top_pts[:, 1], 99))
    y_min_est = y_p1 - 0.000625
    y_max_est = y_p99 + 0.0025
    y0_bbox = 0.5 * ((y_min_est + 0.025) + (y_max_est - 0.10))

    if y0_handle is not None:
        if abs(y0_handle - y0_bbox) < 0.015:
            y0 = 0.5 * (y0_handle + y0_bbox)
        else:
            y0 = y0_handle
    else:
        y0 = y0_bbox

    hook_pts = top_pts[top_pts[:, 1] > y0 + 0.04]
    if hook_pts.shape[0] >= 10:
        x_hk_p2 = float(np.percentile(hook_pts[:, 0], 2))
        x_hk_p98 = float(np.percentile(hook_pts[:, 0], 98))
        hk_span = x_hk_p98 - x_hk_p2
        if 0.035 <= hk_span <= 0.065:
            x0_hook = 0.5 * (x_hk_p2 + x_hk_p98) - 0.175
            if abs(x0_hook - x0) < 0.015:
                x0 = 0.5 * (x0 + x0_hook)
            elif not (0.17 <= x_span <= 0.23):
                x0 = x0_hook

    return np.array([x0, y0, z0], dtype=float)


def compute_pull_target_x(cube_xyz):
    base_x = -0.615
    y_c = float(cube_xyz[1])
    target_dist = 0.44
    if abs(y_c) < target_dist - 0.05:
        x_target = base_x + math.sqrt(target_dist * target_dist - y_c * y_c)
    else:
        x_target = base_x + 0.25
    if x_target > -0.15:
        x_target = -0.15
    if x_target < -0.30:
        x_target = -0.30
    return x_target


def perceive(robot, ctx):
    cube_res = robot.find_color('blue')
    if cube_res is None:
        return False
    cube_xyz = np.array(cube_res[0], dtype=float)
    ctx['cube_xyz'] = cube_xyz
    ctx['cube_yaw'] = float(cube_res[1])

    pts = robot.color_points('red')
    tool_xyz = estimate_tool_origin(pts)
    if tool_xyz is None:
        red_res = robot.find_color('red')
        if red_res is None:
            return False
        red_center = np.array(red_res[0], dtype=float)
        tool_xyz = np.array([red_center[0] - 0.10, red_center[1] - 0.015, 0.025], dtype=float)

    ctx['tool_xyz'] = tool_xyz
    return True


def grasp_tool(robot, ctx):
    tool_xyz = ctx['tool_xyz']
    yaw = 0.0
    z_g = float(tool_xyz[2])
    z_above = z_g + 0.12

    robot.open()

    for dx in (0.035, 0.055, 0.075):
        x_g = float(tool_xyz[0]) + dx
        y_g = float(tool_xyz[1])
        if not robot.move([x_g, y_g, z_above], yaw):
            continue
        if robot.move([x_g, y_g, z_g], yaw):
            robot.close()
            ctx['grasp_dx'] = dx
            ctx['grasp_xyz'] = np.array([x_g, y_g, z_g], dtype=float)
            ctx['grasp_yaw'] = yaw
            ctx['z_lift'] = z_g + 0.10
            ctx['z_hook'] = z_g + 0.005
            return True
        if robot.move([x_g, y_g, z_g + 0.005], yaw):
            robot.close()
            ctx['grasp_dx'] = dx
            ctx['grasp_xyz'] = np.array([x_g, y_g, z_g + 0.005], dtype=float)
            ctx['grasp_yaw'] = yaw
            ctx['z_lift'] = z_g + 0.10
            ctx['z_hook'] = z_g + 0.005
            return True

    return False


def move_to_hook_pose(robot, cube_xyz, dx, z_g, z_lift, z_hook, yaw):
    hook_dx = 0.15 - dx
    hook_dy = 0.0625
    x_c = float(cube_xyz[0])
    y_c = float(cube_xyz[1])
    y_tcp = y_c - hook_dy

    lift_candidates = [z_lift, z_g + 0.08, z_g + 0.065]
    clearance_candidates = [0.045, 0.030, 0.020, 0.015]

    for z_l in lift_candidates:
        for clr in clearance_candidates:
            x_hook_target = x_c + 0.02 + clr
            x_tcp = x_hook_target - hook_dx
            if robot.move([x_tcp, y_tcp, z_l], yaw):
                if robot.move([x_tcp, y_tcp, z_hook], yaw):
                    return np.array([x_tcp, y_tcp, z_hook], dtype=float), z_l
                if robot.move([x_tcp, y_tcp, z_hook + 0.004], yaw):
                    return np.array([x_tcp, y_tcp, z_hook + 0.004], dtype=float), z_l
    return None, z_lift


def hook(robot, ctx):
    grasp_xyz = ctx['grasp_xyz']
    cube_xyz = ctx['cube_xyz']
    dx = float(ctx['grasp_dx'])
    yaw = float(ctx['grasp_yaw'])
    z_g = float(grasp_xyz[2])
    z_lift = float(ctx['z_lift'])
    z_hook = float(ctx['z_hook'])

    lifted = False
    for z_l in (z_lift, z_g + 0.08, z_g + 0.065):
        if robot.move([float(grasp_xyz[0]), float(grasp_xyz[1]), z_l], yaw):
            z_lift = z_l
            lifted = True
            break
    if not lifted:
        return False

    hook_tcp, used_lift = move_to_hook_pose(robot, cube_xyz, dx, z_g, z_lift, z_hook, yaw)
    if hook_tcp is None:
        return False

    ctx['hook_tcp_xyz'] = hook_tcp
    ctx['z_lift'] = used_lift
    return True


def pull_stroke(robot, hook_tcp, cube_xyz, dx, yaw):
    hook_dx = 0.15 - dx
    x_start = float(hook_tcp[0])
    y_tcp = float(hook_tcp[1])
    z_hook = float(hook_tcp[2])

    x_cube_target = compute_pull_target_x(cube_xyz)
    x_hook_end = x_cube_target + 0.02
    x_tcp_end = x_hook_end - hook_dx

    if x_start <= x_tcp_end:
        return x_start

    n_steps = max(1, int(math.ceil((x_start - x_tcp_end) / 0.04)))
    cur_x = x_start
    for idx in range(1, n_steps + 1):
        nx = x_start + (x_tcp_end - x_start) * (float(idx) / float(n_steps))
        if not robot.move([nx, y_tcp, z_hook], yaw):
            break
        cur_x = nx
    return cur_x


def pull(robot, ctx):
    hook_tcp = ctx['hook_tcp_xyz']
    cube_xyz = ctx['cube_xyz']
    dx = float(ctx['grasp_dx'])
    yaw = float(ctx['grasp_yaw'])
    z_g = float(ctx['grasp_xyz'][2])
    z_lift = float(ctx['z_lift'])
    base_x = -0.615
    base_y = 0.0

    cur_x = pull_stroke(robot, hook_tcp, cube_xyz, dx, yaw)
    robot.move([cur_x, float(hook_tcp[1]), z_lift], yaw)

    check = robot.find_color('blue')
    if check is not None:
        new_cube = np.array(check[0], dtype=float)
        dist = math.hypot(float(new_cube[0]) - base_x, float(new_cube[1]) - base_y)
        if dist >= 0.52:
            retry_z_hook = z_g + 0.002
            retry_tcp, used_lift = move_to_hook_pose(
                robot, new_cube, dx, z_g, z_lift, retry_z_hook, yaw
            )
            if retry_tcp is not None:
                cur_x = pull_stroke(robot, retry_tcp, new_cube, dx, yaw)
                robot.move([cur_x, float(retry_tcp[1]), used_lift], yaw)

    return True