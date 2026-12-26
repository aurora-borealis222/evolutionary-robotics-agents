def perceive(robot, ctx):
    pts = robot.color_points('red')
    if pts is None or len(pts) == 0:
        raise ValueError('No red tool points found')
    pts = np.asarray(pts, dtype=float)
    z_med = float(np.median(pts[:, 2]))
    pts = pts[np.abs(pts[:, 2] - z_med) < 0.10]
    if len(pts) == 0:
        raise ValueError('No valid tool points after z filtering')

    z_hi = float(np.percentile(pts[:, 2], 99.0))
    top = pts[pts[:, 2] >= z_hi - 0.015]
    if len(top) < 20:
        top = pts
    top_strict = pts[pts[:, 2] >= z_hi - 0.008]
    if len(top_strict) >= 10:
        tool_z = float(np.median(top_strict[:, 2]) - 0.025)
    else:
        tool_z = float(z_hi - 0.025)

    x_min = float(np.percentile(top[:, 0], 0.5))
    x_max = float(np.percentile(top[:, 0], 99.5))
    y_min = float(np.percentile(top[:, 1], 0.5))
    y_max = float(np.percentile(top[:, 1], 99.5))

    x_span = x_max - x_min
    if 0.16 <= x_span <= 0.24:
        tool_x = 0.5 * (x_min + (x_max - 0.20))
    else:
        tool_x = x_min

    handle = top[top[:, 0] < tool_x + 0.13]
    y_span = y_max - y_min
    if len(handle) >= 20:
        h_ymin = float(np.percentile(handle[:, 1], 1.0))
        h_ymax = float(np.percentile(handle[:, 1], 99.0))
        tool_y = 0.5 * (h_ymin + h_ymax)
    elif 0.09 <= y_span <= 0.16:
        tool_y = 0.5 * ((y_min + 0.025) + (y_max - 0.10))
    else:
        tool_y = y_min + 0.025

    hook_y_max_rel = float(np.clip(y_max - tool_y, 0.08, 0.14))
    hook_pts = top[top[:, 1] > tool_y + 0.04]
    hook_x_inner_rel = 0.15
    if len(hook_pts) >= 10:
        cand_inner = float(np.percentile(hook_pts[:, 0], 1.0)) - tool_x
        if 0.13 <= cand_inner <= 0.17:
            hook_x_inner_rel = cand_inner

    ctx['tool_xyz'] = np.array([tool_x, tool_y, tool_z], dtype=float)
    ctx['hook_x_inner_rel'] = hook_x_inner_rel
    ctx['hook_y_max_rel'] = hook_y_max_rel

    cube_res = robot.find_color('blue')
    if cube_res is None:
        raise ValueError('Blue cube not found')
    ctx['cube_xyz'] = np.array(cube_res[0], dtype=float)


def grasp_tool(robot, ctx):
    tool_xyz = ctx['tool_xyz']
    yaw = 0.0
    grasp_z = float(tool_xyz[2])
    grasp_y = float(tool_xyz[1])

    robot.open()
    chosen_dx = 0.035
    chosen_hover = grasp_z + 0.10
    for dx in (0.035, 0.045, 0.055, 0.065):
        grasp_x = float(tool_xyz[0] + dx)
        hover_ok = False
        for dz in (0.10, 0.08, 0.06):
            if robot.move([grasp_x, grasp_y, grasp_z + dz], yaw):
                chosen_hover = grasp_z + dz
                hover_ok = True
                break
        if hover_ok and robot.move([grasp_x, grasp_y, grasp_z], yaw):
            chosen_dx = dx
            break

    robot.close()
    lift_z = chosen_hover
    for dz in (0.10, 0.085, 0.065):
        if robot.move([float(tool_xyz[0] + chosen_dx), grasp_y, grasp_z + dz], yaw):
            lift_z = grasp_z + dz
            break

    ctx['grasp_dx'] = chosen_dx
    ctx['grasp_z'] = grasp_z
    ctx['hover_z'] = lift_z
    ctx['yaw'] = yaw


def hook(robot, ctx):
    cube_xyz = ctx['cube_xyz']
    grasp_dx = ctx['grasp_dx']
    grasp_z = ctx['grasp_z']
    hover_z = ctx['hover_z']
    yaw = ctx.get('yaw', 0.0)
    hook_x_inner_rel = ctx.get('hook_x_inner_rel', 0.15)
    hook_y_max_rel = ctx.get('hook_y_max_rel', 0.10)

    handle_half_w = 0.025
    cube_half = 0.02
    pocket_y_center = 0.5 * (handle_half_w + hook_y_max_rel)

    base_hook_y = float(cube_xyz[1] - pocket_y_center)
    hook_z = float(grasp_z + 0.004)
    sign_to_zero = -1.0 if base_hook_y > 0.0 else 1.0

    y_shifts = (0.0, sign_to_zero * 0.012, -sign_to_zero * 0.012)
    clearances = (0.030, 0.025, 0.020, 0.015, 0.010, 0.005)
    over_zs = (hover_z, grasp_z + 0.085, grasp_z + 0.065)

    chosen_tcp = np.array([float(cube_xyz[0] + cube_half + 0.03 - hook_x_inner_rel + grasp_dx),
                           base_hook_y, hook_z], dtype=float)
    placed = False
    for y_shift in y_shifts:
        cand_y = base_hook_y + y_shift
        for clearance in clearances:
            cand_x = float(cube_xyz[0] + cube_half + clearance - hook_x_inner_rel + grasp_dx)
            over_ok = False
            for z_over in over_zs:
                if robot.move([cand_x, cand_y, float(z_over)], yaw):
                    over_ok = True
                    break
            if not over_ok:
                continue
            if robot.move([cand_x, cand_y, hook_z], yaw):
                chosen_tcp = np.array([cand_x, cand_y, hook_z], dtype=float)
                placed = True
                break
        if placed:
            break

    ctx['hook_tcp'] = chosen_tcp


def pull(robot, ctx):
    hook_tcp = ctx['hook_tcp']
    cube_xyz = ctx['cube_xyz']
    grasp_dx = ctx['grasp_dx']
    grasp_z = ctx['grasp_z']
    hover_z = ctx['hover_z']
    yaw = ctx.get('yaw', 0.0)
    hook_x_inner_rel = ctx.get('hook_x_inner_rel', 0.15)
    hook_y_max_rel = ctx.get('hook_y_max_rel', 0.10)

    base_x = -0.615
    base_y = 0.0
    cube_half = 0.02
    handle_half_w = 0.025
    pocket_y_center = 0.5 * (handle_half_w + hook_y_max_rel)

    cur_x = float(hook_tcp[0])
    cur_y = float(hook_tcp[1])
    cur_z = float(hook_tcp[2])

    cy = float(cube_xyz[1])
    if abs(cy) < 0.45:
        target_cube_x = base_x + math.sqrt(0.45 * 0.45 - cy * cy)
    else:
        target_cube_x = base_x + 0.30
    target_cube_x = max(target_cube_x, -0.25)
    target_tcp_x = float(target_cube_x + cube_half - hook_x_inner_rel + grasp_dx)

    step = 0.04
    if target_tcp_x < cur_x:
        dist_pull = cur_x - target_tcp_x
        n_steps = max(1, int(math.ceil(dist_pull / step)))
        for idx in range(1, n_steps + 1):
            next_x = cur_x - (dist_pull * idx / n_steps)
            if not robot.move([next_x, cur_y, cur_z], yaw):
                break
            last_x = next_x
        else:
            last_x = target_tcp_x
        cur_x = last_x

    robot.move([cur_x, cur_y, max(hover_z, cur_z + 0.09)], yaw)

    cube_res = robot.find_color('blue')
    if cube_res is None:
        return
    c_now = np.array(cube_res[0], dtype=float)
    dist_base = math.hypot(float(c_now[0]) - base_x, float(c_now[1]) - base_y)
    if dist_base < 0.56:
        return

    retry_y = float(c_now[1] - pocket_y_center)
    retry_z = float(grasp_z + 0.004)
    placed = False
    retry_x = cur_x
    for clearance in (0.030, 0.020, 0.010):
        cand_x = float(c_now[0] + cube_half + clearance - hook_x_inner_rel + grasp_dx)
        if robot.move([cand_x, retry_y, hover_z], yaw):
            if robot.move([cand_x, retry_y, retry_z], yaw):
                retry_x = cand_x
                placed = True
                break
    if not placed:
        return

    cy_now = float(c_now[1])
    if abs(cy_now) < 0.45:
        target_cube_x = base_x + math.sqrt(0.45 * 0.45 - cy_now * cy_now)
    else:
        target_cube_x = base_x + 0.30
    target_cube_x = max(target_cube_x, -0.28)
    target_tcp_x = float(target_cube_x + cube_half - hook_x_inner_rel + grasp_dx)

    if target_tcp_x < retry_x:
        dist_pull = retry_x - target_tcp_x
        n_steps = max(1, int(math.ceil(dist_pull / step)))
        last_x = retry_x
        for idx in range(1, n_steps + 1):
            next_x = retry_x - (dist_pull * idx / n_steps)
            if not robot.move([next_x, retry_y, retry_z], yaw):
                break
            last_x = next_x
        robot.move([last_x, retry_y, max(hover_z, retry_z + 0.09)], yaw)