def perceive(robot, ctx):
    pts = robot.color_points('red')
    if pts is None or len(pts) == 0:
        raise ValueError('No red tool points found')
    pts = np.asarray(pts, dtype=float)
    valid = np.all(np.isfinite(pts), axis=1)
    pts = pts[valid]
    if len(pts) < 10:
        raise ValueError('Too few valid red tool points found')

    med_xy = np.median(pts[:, :2], axis=0)
    dist_xy = np.linalg.norm(pts[:, :2] - med_xy, axis=1)
    pts = pts[dist_xy < 0.4]
    if len(pts) < 10:
        raise ValueError('Too few red tool points after outlier filtering')

    z_raw_high = float(np.percentile(pts[:, 2], 98))
    top_pts = pts[pts[:, 2] >= z_raw_high - 0.015]
    if len(top_pts) >= 20:
        z_high = float(np.median(top_pts[:, 2]))
        use_pts = top_pts
    else:
        z_high = z_raw_high
        upper = pts[pts[:, 2] >= z_high - 0.035]
        use_pts = upper if len(upper) >= 10 else pts

    table_z = z_high - 0.05
    tool_z = table_z + 0.025

    x_min = float(np.percentile(use_pts[:, 0], 0.5))
    x_max = float(np.percentile(use_pts[:, 0], 99.5))
    tool_x = 0.5 * (x_min + x_max) - 0.10

    handle_pts = use_pts[use_pts[:, 0] < tool_x + 0.13]
    if len(handle_pts) >= 5:
        hy_min = float(np.percentile(handle_pts[:, 1], 0.5))
        hy_max = float(np.percentile(handle_pts[:, 1], 99.5))
        tool_y = 0.5 * (hy_min + hy_max)
        handle_y_max = hy_max
    else:
        tool_y = float(np.percentile(use_pts[:, 1], 0.5)) + 0.025
        handle_y_max = tool_y + 0.025

    hook_tip = use_pts[use_pts[:, 1] > tool_y + 0.04]
    if len(hook_tip) >= 5:
        hook_inner_x = float(np.percentile(hook_tip[:, 0], 0.5))
        hook_outer_x = float(np.percentile(hook_tip[:, 0], 99.5))
        hook_y_max = float(np.percentile(hook_tip[:, 1], 99.5))
        if 0.035 < (hook_outer_x - hook_inner_x) < 0.065:
            hook_x_origin = 0.5 * (hook_inner_x + hook_outer_x) - 0.175
            tool_x = 0.5 * (tool_x + hook_x_origin)
    else:
        hook_inner_x = tool_x + 0.15
        hook_y_max = tool_y + 0.10

    ctx['tool_xyz'] = np.array([tool_x, tool_y, tool_z], dtype=float)
    ctx['table_z'] = float(table_z)
    ctx['hook_inner_x'] = float(hook_inner_x)
    ctx['hook_y_max'] = float(hook_y_max)
    ctx['handle_y_max'] = float(handle_y_max)

    cube_res = robot.find_color('blue')
    if cube_res is None:
        raise ValueError('Blue cube not found')
    ctx['cube_xyz'] = np.asarray(cube_res[0], dtype=float)


def grasp_tool(robot, ctx):
    tool_xyz = ctx['tool_xyz']
    grip_yaw = 0.0
    grip_z = float(tool_xyz[2] + 0.004)
    grip_y = float(tool_xyz[1])

    robot.open()

    grasped = False
    chosen_grip_x = float(tool_xyz[0] + 0.035)
    for dx in (0.035, 0.05, 0.07):
        gx = float(tool_xyz[0] + dx)
        if robot.move([gx, grip_y, grip_z + 0.10], grip_yaw):
            if robot.move([gx, grip_y, grip_z], grip_yaw):
                chosen_grip_x = gx
                grasped = True
                break
        elif robot.move([gx, grip_y, grip_z + 0.08], grip_yaw):
            if robot.move([gx, grip_y, grip_z], grip_yaw):
                chosen_grip_x = gx
                grasped = True
                break

    if not grasped:
        raise RuntimeError('Failed to reach tool grasp pose')

    robot.close()

    lift_z = grip_z + 0.09
    if not robot.move([chosen_grip_x, grip_y, lift_z], grip_yaw):
        lift_z = grip_z + 0.07
        robot.move([chosen_grip_x, grip_y, lift_z], grip_yaw)

    grip_xyz = np.array([chosen_grip_x, grip_y, grip_z], dtype=float)
    ctx['grip_xyz'] = grip_xyz
    ctx['grip_yaw'] = grip_yaw
    ctx['grip_z'] = grip_z
    ctx['grip_offset'] = grip_xyz - tool_xyz
    ctx['tool_lift_z'] = float(lift_z)


def hook(robot, ctx):
    tool_xyz = ctx['tool_xyz']
    cube_xyz = ctx['cube_xyz']
    grip_offset = ctx['grip_offset']
    grip_yaw = ctx['grip_yaw']
    grip_z = ctx['grip_z']

    hook_inner_dx = ctx['hook_inner_x'] - tool_xyz[0]
    hook_y_mid = 0.5 * (ctx['handle_y_max'] + ctx['hook_y_max'])
    hook_center_dy = hook_y_mid - tool_xyz[1]

    tcp_to_hook_inner_x = float(hook_inner_dx - grip_offset[0])
    tcp_to_hook_center_y = float(hook_center_dy - grip_offset[1])

    pull_z = float(grip_z + 0.003)
    target_tcp_y = float(cube_xyz[1] - tcp_to_hook_center_y)

    placed = False
    chosen_tcp_x = None
    chosen_pull_z = pull_z

    for clearance in (0.028, 0.020, 0.014, 0.009):
        tx = float((cube_xyz[0] + 0.02 + clearance) - tcp_to_hook_inner_x)
        for lift_off in (0.09, 0.075, 0.065):
            lz = float(grip_z + lift_off)
            if robot.move([tx, target_tcp_y, lz], grip_yaw):
                for pz in (pull_z, pull_z + 0.005, pull_z + 0.010):
                    if robot.move([tx, target_tcp_y, pz], grip_yaw):
                        chosen_tcp_x = tx
                        chosen_pull_z = pz
                        placed = True
                        break
                if placed:
                    break
        if placed:
            break

    if not placed:
        raise RuntimeError('Failed to place hook behind cube')

    ctx['hook_tcp_xyz'] = np.array([chosen_tcp_x, target_tcp_y, chosen_pull_z], dtype=float)
    ctx['pull_z'] = float(chosen_pull_z)
    ctx['tcp_to_hook_inner_x'] = tcp_to_hook_inner_x
    ctx['tcp_to_hook_center_y'] = tcp_to_hook_center_y


def pull(robot, ctx):
    base_x = -0.615
    base_y = 0.0
    grip_yaw = ctx['grip_yaw']
    pull_z = ctx['pull_z']
    tcp_to_hook_inner_x = ctx['tcp_to_hook_inner_x']
    tcp_to_hook_center_y = ctx['tcp_to_hook_center_y']

    start_x = float(ctx['hook_tcp_xyz'][0])
    start_y = float(ctx['hook_tcp_xyz'][1])
    cube_y = float(ctx['cube_xyz'][1])

    desired_dist = 0.40
    if abs(cube_y) < 0.36:
        dx_target = math.sqrt(max(0.04, desired_dist * desired_dist - cube_y * cube_y))
        cube_x_target = base_x + dx_target
    else:
        cube_x_target = base_x + 0.20

    end_tcp_x = cube_x_target + 0.02 - tcp_to_hook_inner_x
    min_tcp_x = base_x + 0.25
    if end_tcp_x < min_tcp_x:
        end_tcp_x = min_tcp_x

    if end_tcp_x < start_x:
        step = 0.03
        n_steps = max(1, int(math.ceil((start_x - end_tcp_x) / step)))
        for idx in range(1, n_steps + 1):
            frac = float(idx) / float(n_steps)
            cur_x = start_x + (end_tcp_x - start_x) * frac
            if not robot.move([cur_x, start_y, pull_z], grip_yaw):
                break

    res = robot.find_color('blue')
    if res is not None:
        new_cube = np.asarray(res[0], dtype=float)
        dist = math.hypot(float(new_cube[0]) - base_x, float(new_cube[1]) - base_y)
        if dist >= 0.52:
            lift_z = pull_z + 0.08
            robot.move([end_tcp_x, start_y, lift_z], grip_yaw)
            retry_y = float(new_cube[1] - tcp_to_hook_center_y)
            retry_x = float((new_cube[0] + 0.02 + 0.025) - tcp_to_hook_inner_x)
            if robot.move([retry_x, retry_y, lift_z], grip_yaw):
                if robot.move([retry_x, retry_y, pull_z], grip_yaw):
                    retry_end_x = max(min_tcp_x, (base_x + 0.25) + 0.02 - tcp_to_hook_inner_x)
                    if retry_end_x < retry_x:
                        n_steps = max(1, int(math.ceil((retry_x - retry_end_x) / 0.03)))
                        for idx in range(1, n_steps + 1):
                            frac = float(idx) / float(n_steps)
                            cur_x = retry_x + (retry_end_x - retry_x) * frac
                            if not robot.move([cur_x, retry_y, pull_z], grip_yaw):
                                break
        ctx['cube_xyz'] = new_cube