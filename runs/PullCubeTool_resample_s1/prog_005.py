def perceive(robot, ctx):
    pts = robot.color_points('red')
    tool_xyz = None
    if pts is not None and len(pts) > 0:
        pts = np.asarray(pts, dtype=float)
        if pts.ndim == 2 and pts.shape[1] == 3 and len(pts) >= 10:
            med = np.median(pts, axis=0)
            inlier = np.all(np.abs(pts - med) < 0.25, axis=1)
            if np.count_nonzero(inlier) >= 10:
                pts = pts[inlier]
            z_top = float(np.percentile(pts[:, 2], 95))
            top_pts = pts[pts[:, 2] > z_top - 0.015]
            if len(top_pts) < 20:
                top_pts = pts
            x_min = float(np.percentile(top_pts[:, 0], 0.5))
            x_max = float(np.percentile(top_pts[:, 0], 99.5))
            y_min = float(np.percentile(top_pts[:, 1], 0.5))
            y_max = float(np.percentile(top_pts[:, 1], 99.5))
            span_x = x_max - x_min
            if 0.15 < span_x < 0.25:
                tool_x = 0.5 * (x_min + (x_max - 0.2))
            else:
                tool_x = x_min
            handle_pts = top_pts[top_pts[:, 0] < tool_x + 0.12]
            if len(handle_pts) >= 10:
                hy_min = float(np.percentile(handle_pts[:, 1], 0.5))
                hy_max = float(np.percentile(handle_pts[:, 1], 99.5))
                tool_y = 0.5 * (hy_min + hy_max)
            else:
                tool_y = 0.5 * ((y_min + 0.025) + (y_max - 0.10))
            tool_z = 0.025
            tool_xyz = np.array([tool_x, tool_y, tool_z], dtype=float)

    if tool_xyz is None:
        red = robot.find_color('red')
        if red is None:
            raise RuntimeError('Red tool not found')
        r_xyz, r_yaw = red
        tool_xyz = np.array([float(r_xyz[0]), float(r_xyz[1]), 0.025], dtype=float)

    blue = robot.find_color('blue')
    if blue is None:
        raise RuntimeError('Blue cube not found')
    cube_xyz, cube_yaw = blue

    ctx['tool_xyz'] = tool_xyz
    ctx['cube_xyz'] = np.array(cube_xyz, dtype=float)
    ctx['cube_yaw'] = float(cube_yaw)


def grasp_tool(robot, ctx):
    tool_xyz = ctx['tool_xyz']
    tx, ty = float(tool_xyz[0]), float(tool_xyz[1])
    grasp_yaw = 0.0
    grasp_z = 0.025
    work_z = 0.030
    travel_z = 0.16

    robot.open()

    grasped = False
    chosen_dx = 0.045
    for dx in (0.045, 0.06, 0.08, 0.10):
        gx = tx + dx
        gy = ty
        if not robot.move([gx, gy, travel_z], grasp_yaw):
            continue
        if not robot.move([gx, gy, grasp_z], grasp_yaw):
            continue
        robot.close()
        if not robot.move([gx, gy, travel_z], grasp_yaw):
            travel_z = 0.12
            robot.move([gx, gy, travel_z], grasp_yaw)
        chosen_dx = dx
        grasped = True
        break

    if not grasped:
        raise RuntimeError('Failed to grasp tool')

    ctx['grasp_dx'] = chosen_dx
    ctx['grasp_yaw'] = grasp_yaw
    ctx['work_z'] = work_z
    ctx['travel_z'] = travel_z


def hook(robot, ctx):
    cube_xyz = ctx['cube_xyz']
    cx, cy = float(cube_xyz[0]), float(cube_xyz[1])
    grasp_dx = float(ctx.get('grasp_dx', 0.045))
    grasp_yaw = float(ctx.get('grasp_yaw', 0.0))
    work_z = float(ctx.get('work_z', 0.030))
    travel_z = float(ctx.get('travel_z', 0.16))

    hook_center_dy = 0.0625
    tcp_y = cy - hook_center_dy
    hook_inner_dx = 0.15 - grasp_dx

    placed = False
    for approach_z in (travel_z, 0.11):
        for margin in (0.03, 0.02, 0.015, 0.01, 0.005, 0.0):
            tcp_x = (cx + 0.02 + margin) - hook_inner_dx
            if not robot.move([tcp_x, tcp_y, approach_z], grasp_yaw):
                continue
            if robot.move([tcp_x, tcp_y, work_z], grasp_yaw):
                ctx['hook_tcp_xy'] = np.array([tcp_x, tcp_y], dtype=float)
                ctx['hook_margin'] = margin
                placed = True
                break
        if placed:
            break

    if not placed:
        raise RuntimeError('Failed to place hook behind cube')


def pull(robot, ctx):
    cube_xyz = ctx['cube_xyz']
    cy = float(cube_xyz[1])
    grasp_dx = float(ctx.get('grasp_dx', 0.045))
    grasp_yaw = float(ctx.get('grasp_yaw', 0.0))
    work_z = float(ctx.get('work_z', 0.030))
    travel_z = float(ctx.get('travel_z', 0.16))
    hook_tcp_xy = ctx['hook_tcp_xy']
    start_x, tcp_y = float(hook_tcp_xy[0]), float(hook_tcp_xy[1])

    base_x = -0.615
    base_y = 0.0
    target_dist = 0.45
    dy = cy - base_y
    if abs(dy) < target_dist:
        dx_max = math.sqrt(target_dist * target_dist - dy * dy)
    else:
        dx_max = 0.35
    cube_x_target = base_x + dx_max

    hook_inner_dx = 0.15 - grasp_dx
    tcp_x_target = (cube_x_target + 0.02) - hook_inner_dx
    tcp_x_target = max(tcp_x_target, -0.32)

    last_x = start_x
    dist = start_x - tcp_x_target
    if dist > 0.0:
        step = 0.03
        n_steps = max(1, int(math.ceil(dist / step)))
        for i in range(1, n_steps + 1):
            x_i = start_x - dist * (float(i) / float(n_steps))
            if not robot.move([x_i, tcp_y, work_z], grasp_yaw):
                break
            last_x = x_i

    robot.move([last_x + 0.02, tcp_y, work_z], grasp_yaw)
    robot.move([last_x + 0.02, tcp_y, travel_z], grasp_yaw)