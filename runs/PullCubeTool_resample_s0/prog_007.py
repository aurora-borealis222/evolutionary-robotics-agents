def estimate_tool_origin(robot):
    raw_pts = robot.color_points('red')
    if raw_pts is not None:
        pts = np.asarray(raw_pts, dtype=float)
        if pts.ndim == 2 and pts.shape[1] == 3 and len(pts) > 0:
            pts = pts[np.all(np.isfinite(pts), axis=1)]
            above = pts[pts[:, 2] > 0.01]
            if len(above) >= 20:
                pts = above
            if len(pts) >= 5:
                z_top = np.percentile(pts[:, 2], 95)
                top = pts[pts[:, 2] >= z_top - 0.015]
                if len(top) < 20:
                    top = pts
                x_min = np.percentile(top[:, 0], 0.5)
                x_max = np.percentile(top[:, 0], 99.5)
                x0 = 0.5 * (x_min + (x_max - 0.20))

                handle_pts = top[(top[:, 0] >= x0 + 0.01) & (top[:, 0] <= x0 + 0.13)]
                if len(handle_pts) >= 10:
                    y_min_h = np.percentile(handle_pts[:, 1], 0.5)
                    y_max_h = np.percentile(handle_pts[:, 1], 99.5)
                    y0 = 0.5 * (y_min_h + y_max_h)
                else:
                    y_min_all = np.percentile(top[:, 1], 0.5)
                    y_max_all = np.percentile(top[:, 1], 99.5)
                    y0 = 0.5 * ((y_min_all + 0.025) + (y_max_all - 0.10))
                return np.array([float(x0), float(y0), 0.025], dtype=float)

    found = robot.find_color('red')
    if found is None:
        raise RuntimeError('Red tool not found')
    c = np.asarray(found[0], dtype=float)
    return np.array([c[0] - 0.10, c[1] - 0.025, 0.025], dtype=float)


def tool_z_info(robot):
    raw_pts = robot.color_points('red')
    if raw_pts is None:
        return None, None
    pts = np.asarray(raw_pts, dtype=float)
    if pts.ndim != 2 or pts.shape[1] != 3 or len(pts) < 5:
        return None, None
    pts = pts[np.all(np.isfinite(pts), axis=1)]
    if len(pts) < 5:
        return None, None
    z_top = float(np.percentile(pts[:, 2], 90))
    return z_top, pts


def refine_grasp_offsets(pts, tcp_xy, dx_nom, dy_nom):
    z_top = np.percentile(pts[:, 2], 95)
    top = pts[pts[:, 2] >= z_top - 0.015]
    if len(top) < 15:
        return dx_nom, dy_nom
    x_max = np.percentile(top[:, 0], 99.5)
    tx = x_max - 0.20
    handle_pts = top[(top[:, 0] >= tx + 0.07) & (top[:, 0] <= tx + 0.135)]
    if len(handle_pts) < 10:
        return dx_nom, dy_nom
    y_min_h = np.percentile(handle_pts[:, 1], 0.5)
    y_max_h = np.percentile(handle_pts[:, 1], 99.5)
    ty = 0.5 * (y_min_h + y_max_h)
    dx = float(tcp_xy[0] - tx)
    dy = float(tcp_xy[1] - ty)
    if abs(dx - dx_nom) < 0.04 and abs(dy - dy_nom) < 0.03:
        return dx, dy
    return dx_nom, dy_nom


def move_linear(robot, start_xyz, end_xyz, yaw, step_size=0.025):
    start = np.asarray(start_xyz, dtype=float)
    end = np.asarray(end_xyz, dtype=float)
    diff = end - start
    dist = float(np.linalg.norm(diff))
    if dist < 1e-6:
        return True, start
    steps = max(1, int(math.ceil(dist / step_size)))
    last = start
    for i in range(1, steps + 1):
        alpha = float(i) / float(steps)
        target = start + alpha * diff
        if not robot.move(target.tolist(), yaw):
            return False, last
        last = target
    return True, last


def move_to_hook_pose(robot, cube_xyz, dx_handle, dy_handle, z_grasp, grasp_yaw, current_xyz):
    cx = float(cube_xyz[0])
    cy = float(cube_xyz[1])
    cur = np.asarray(current_xyz, dtype=float)
    hook_offset_y = 0.062
    tcp_y = cy + dy_handle - hook_offset_y

    z_safe_candidates = [0.115, 0.095, 0.080]
    clearance_candidates = [0.040, 0.025, 0.015]
    z_pull_candidates = [z_grasp + 0.008, z_grasp + 0.012, z_grasp + 0.004]

    reached_xy = False
    hook_top = cur

    for z_safe in z_safe_candidates:
        lift_pt = np.array([cur[0], cur[1], z_safe], dtype=float)
        if not move_linear(robot, cur, lift_pt, grasp_yaw, step_size=0.04)[0]:
            if not robot.move(lift_pt.tolist(), grasp_yaw):
                continue
        cur = lift_pt

        for clearance in clearance_candidates:
            hook_inner_x = cx + 0.02 + clearance
            tcp_x = hook_inner_x - (0.15 - dx_handle)
            dest = np.array([tcp_x, tcp_y, z_safe], dtype=float)

            if robot.move(dest.tolist(), grasp_yaw):
                reached_xy = True
                hook_top = dest
                break

            ok, last = move_linear(robot, cur, dest, grasp_yaw, step_size=0.04)
            if ok:
                reached_xy = True
                hook_top = dest
                break
            cur = last

            mid_y = np.array([cur[0], tcp_y, z_safe], dtype=float)
            ok_y, last_y = move_linear(robot, cur, mid_y, grasp_yaw, step_size=0.04)
            if ok_y:
                ok_x, last_x = move_linear(robot, mid_y, dest, grasp_yaw, step_size=0.04)
                if ok_x:
                    reached_xy = True
                    hook_top = dest
                    break
                cur = last_x
            else:
                cur = last_y

        if reached_xy:
            break

    if not reached_xy:
        return False, cur, z_grasp + 0.008

    for z_pull in z_pull_candidates:
        low = np.array([hook_top[0], hook_top[1], z_pull], dtype=float)
        ok, last = move_linear(robot, hook_top, low, grasp_yaw, step_size=0.025)
        if ok:
            return True, low, z_pull
        hook_top = last

    return False, hook_top, z_grasp + 0.008


def perceive(robot, ctx):
    tool_xyz = estimate_tool_origin(robot)
    cube_res = robot.find_color('blue')
    if cube_res is None:
        raise RuntimeError('Blue cube not found')
    cube_xyz = np.asarray(cube_res[0], dtype=float)
    ctx['tool_xyz'] = tool_xyz
    ctx['cube_xyz'] = cube_xyz


def grasp_tool(robot, ctx):
    dx_nom = 0.035
    dy_nom = 0.0
    z_grasp = 0.025
    z_above = 0.12
    z_lift = 0.11

    tool_xyz = np.asarray(ctx['tool_xyz'], dtype=float)
    yaws = [0.0, math.pi / 2.0]

    for idx, yaw in enumerate(yaws):
        if idx > 0:
            tool_xyz = estimate_tool_origin(robot)
            ctx['tool_xyz'] = tool_xyz

        gx = float(tool_xyz[0] + dx_nom)
        gy = float(tool_xyz[1] + dy_nom)

        robot.open()
        if not robot.move([gx, gy, z_above], yaw):
            continue

        moved_down = robot.move([gx, gy, z_grasp], yaw)
        if not moved_down:
            moved_down = robot.move([gx, gy, z_grasp + 0.004], yaw)
        if not moved_down:
            continue

        robot.close()

        lifted_z = z_lift
        if not robot.move([gx, gy, lifted_z], yaw):
            lifted_z = 0.095
            robot.move([gx, gy, lifted_z], yaw)

        z_top, pts = tool_z_info(robot)
        if z_top is not None and z_top > 0.080:
            dx_handle, dy_handle = refine_grasp_offsets(pts, [gx, gy], dx_nom, dy_nom)
            ctx['grasp_yaw'] = yaw
            ctx['dx_handle'] = dx_handle
            ctx['dy_handle'] = dy_handle
            ctx['z_grasp'] = z_grasp
            ctx['tcp_xyz'] = np.array([gx, gy, lifted_z], dtype=float)
            return

        robot.open()
        robot.move([gx, gy, z_above], yaw)

    ctx['grasp_yaw'] = 0.0
    ctx['dx_handle'] = dx_nom
    ctx['dy_handle'] = dy_nom
    ctx['z_grasp'] = z_grasp
    ctx['tcp_xyz'] = np.array([tool_xyz[0] + dx_nom, tool_xyz[1] + dy_nom, z_lift], dtype=float)


def hook(robot, ctx):
    cube_xyz = np.asarray(ctx['cube_xyz'], dtype=float)
    dx_handle = float(ctx.get('dx_handle', 0.035))
    dy_handle = float(ctx.get('dy_handle', 0.0))
    z_grasp = float(ctx.get('z_grasp', 0.025))
    grasp_yaw = float(ctx.get('grasp_yaw', 0.0))
    current_xyz = np.asarray(ctx['tcp_xyz'], dtype=float)

    ok, hook_xyz, z_pull = move_to_hook_pose(
        robot, cube_xyz, dx_handle, dy_handle, z_grasp, grasp_yaw, current_xyz
    )
    ctx['tcp_xyz'] = hook_xyz
    ctx['z_pull'] = z_pull
    ctx['hook_ok'] = ok


def pull(robot, ctx):
    base_x = -0.615
    base_y = 0.0

    tcp_xyz = np.asarray(ctx['tcp_xyz'], dtype=float)
    z_pull = float(ctx.get('z_pull', 0.033))
    z_grasp = float(ctx.get('z_grasp', 0.025))
    grasp_yaw = float(ctx.get('grasp_yaw', 0.0))
    dx_handle = float(ctx.get('dx_handle', 0.035))
    dy_handle = float(ctx.get('dy_handle', 0.0))
    cube_xyz = np.asarray(ctx['cube_xyz'], dtype=float)

    for attempt in range(2):
        cx_target = -0.18 if attempt == 0 else -0.20
        target_x = cx_target - (0.13 - dx_handle)
        target_y = float(tcp_xyz[1])
        if cube_xyz[1] > 0.25:
            shift_y = min(float(cube_xyz[1]) - 0.15, 0.12)
            target_y = target_y - shift_y

        dist_from_base = math.hypot(target_x - base_x, target_y - base_y)
        if dist_from_base < 0.30 and target_x < base_x + 0.30:
            dy_base = target_y - base_y
            min_dx = math.sqrt(max(0.0, 0.30 * 0.30 - dy_base * dy_base))
            target_x = max(target_x, base_x + min_dx)

        target_xyz = np.array([target_x, target_y, z_pull], dtype=float)
        start_pull = np.array([tcp_xyz[0], tcp_xyz[1], z_pull], dtype=float)
        ok, last_xyz = move_linear(robot, start_pull, target_xyz, grasp_yaw, step_size=0.025)
        tcp_xyz = last_xyz

        lift_xyz = np.array([tcp_xyz[0], tcp_xyz[1], 0.12], dtype=float)
        if not move_linear(robot, tcp_xyz, lift_xyz, grasp_yaw, step_size=0.04)[0]:
            robot.move(lift_xyz.tolist(), grasp_yaw)
        tcp_xyz = lift_xyz

        retreat_xyz = np.array([max(base_x + 0.30, tcp_xyz[0] - 0.04), tcp_xyz[1], 0.12], dtype=float)
        if robot.move(retreat_xyz.tolist(), grasp_yaw):
            tcp_xyz = retreat_xyz

        cube_res = robot.find_color('blue')
        if cube_res is None:
            break
        cube_xyz = np.asarray(cube_res[0], dtype=float)
        ctx['cube_xyz'] = cube_xyz
        cube_dist = math.hypot(float(cube_xyz[0]) - base_x, float(cube_xyz[1]) - base_y)
        if cube_dist < 0.56:
            break

        if attempt == 0:
            ok_hook, hook_xyz, z_pull = move_to_hook_pose(
                robot, cube_xyz, dx_handle, dy_handle, z_grasp, grasp_yaw, tcp_xyz
            )
            if not ok_hook:
                break
            tcp_xyz = hook_xyz

    ctx['tcp_xyz'] = tcp_xyz