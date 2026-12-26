def perceive(robot, ctx):
    pts = robot.color_points('red')
    if pts is not None and len(pts) > 0:
        pts = np.asarray(pts, dtype=float)
        z_top = np.percentile(pts[:, 2], 98)
        top = pts[pts[:, 2] >= z_top - 0.015]
        if len(top) < 20:
            top = pts
        x_min = np.percentile(top[:, 0], 0.5)
        x_max = np.percentile(top[:, 0], 99.5)
        y_min = np.percentile(top[:, 1], 0.5)
        y_max = np.percentile(top[:, 1], 99.5)
        ox = 0.5 * (x_min + (x_max - 0.20))
        oy = 0.5 * ((y_min + 0.025) + (y_max - 0.10))
        tool_xyz = np.array([ox, oy, 0.025], dtype=float)
    else:
        red_res = robot.find_color('red')
        red_xyz = np.asarray(red_res[0], dtype=float)
        tool_xyz = np.array([red_xyz[0] - 0.1205, red_xyz[1] - 0.0170, 0.025], dtype=float)

    cube_res = robot.find_color('blue')
    cube_xyz = np.asarray(cube_res[0], dtype=float)

    ctx['tool_xyz'] = tool_xyz
    ctx['cube_xyz'] = cube_xyz
    ctx['cube_yaw'] = float(cube_res[1])


def grasp_tool(robot, ctx):
    tool_xyz = np.asarray(ctx['tool_xyz'], dtype=float)
    hover_z = 0.18
    grasp_z = 0.025
    pull_z = 0.030
    yaw = 0.0

    robot.open()

    chosen_dx = 0.035
    for grasp_dx in (0.035, 0.045, 0.055):
        gx = float(tool_xyz[0] + grasp_dx)
        gy = float(tool_xyz[1])
        if not robot.move([gx, gy, hover_z], yaw):
            continue
        if not robot.move([gx, gy, grasp_z], yaw):
            robot.move([gx, gy, hover_z], yaw)
            continue
        robot.close()
        robot.move([gx, gy, hover_z], yaw)
        chosen_dx = grasp_dx
        break

    ctx['grasp_dx'] = chosen_dx
    ctx['hover_z'] = hover_z
    ctx['pull_z'] = pull_z
    ctx['yaw'] = yaw


def hook(robot, ctx):
    cube_xyz = np.asarray(ctx['cube_xyz'], dtype=float)
    grasp_dx = float(ctx.get('grasp_dx', 0.035))
    hover_z = float(ctx.get('hover_z', 0.18))
    pull_z = float(ctx.get('pull_z', 0.030))
    yaw = float(ctx.get('yaw', 0.0))

    cx = float(cube_xyz[0])
    cy = float(cube_xyz[1])

    hook_tcp_x = cx + 0.02 + 0.025 - 0.15 + grasp_dx
    hook_tcp_y = cy - 0.0625

    placed = False
    for notch_y in (0.0625, 0.055):
        for clearance_x in (0.025, 0.015, 0.008):
            tx = cx + 0.02 + clearance_x - 0.15 + grasp_dx
            ty = cy - notch_y
            if not robot.move([tx, ty, hover_z], yaw):
                continue
            if robot.move([tx, ty, pull_z], yaw):
                hook_tcp_x = tx
                hook_tcp_y = ty
                placed = True
                break
            if robot.move([tx, ty, pull_z + 0.003], yaw):
                hook_tcp_x = tx
                hook_tcp_y = ty
                ctx['pull_z'] = pull_z + 0.003
                placed = True
                break
        if placed:
            break

    ctx['hook_tcp_x'] = hook_tcp_x
    ctx['hook_tcp_y'] = hook_tcp_y


def pull(robot, ctx):
    base_x = -0.615
    base_y = 0.0
    grasp_dx = float(ctx.get('grasp_dx', 0.035))
    hover_z = float(ctx.get('hover_z', 0.18))
    pull_z = float(ctx.get('pull_z', 0.030))
    yaw = float(ctx.get('yaw', 0.0))

    start_x = float(ctx['hook_tcp_x'])
    hook_y = float(ctx['hook_tcp_y'])
    cube_xyz = np.asarray(ctx['cube_xyz'], dtype=float)
    cy = float(cube_xyz[1])

    for attempt in range(2):
        target_dist = 0.42
        dy = cy - base_y
        if abs(dy) < target_dist:
            target_cube_x = base_x + math.sqrt(target_dist * target_dist - dy * dy)
        else:
            target_cube_x = base_x + 0.20

        target_tcp_x = target_cube_x + grasp_dx - 0.13
        target_tcp_x = max(target_tcp_x, -0.35)

        curr_x = start_x
        if target_tcp_x < start_x:
            n_steps = max(1, int(math.ceil((start_x - target_tcp_x) / 0.04)))
            for i in range(1, n_steps + 1):
                tx = start_x + (target_tcp_x - start_x) * (float(i) / n_steps)
                if not robot.move([tx, hook_y, pull_z], yaw):
                    break
                curr_x = tx

        robot.move([curr_x, hook_y, hover_z], yaw)
        clear_y = max(hook_y - 0.10, -0.35)
        robot.move([curr_x, clear_y, hover_z], yaw)

        res = robot.find_color('blue')
        if res is None:
            break
        cube_now = np.asarray(res[0], dtype=float)
        ctx['cube_xyz'] = cube_now
        dist = math.hypot(float(cube_now[0]) - base_x, float(cube_now[1]) - base_y)
        if dist < 0.52 or attempt == 1:
            break

        cx = float(cube_now[0])
        cy = float(cube_now[1])
        start_x = cx + 0.02 + 0.025 - 0.15 + grasp_dx
        hook_y = cy - 0.0625
        if not robot.move([start_x, hook_y, hover_z], yaw):
            break
        if not robot.move([start_x, hook_y, pull_z], yaw):
            break