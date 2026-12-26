def perceive(robot, ctx):
    pts = np.asarray(robot.color_points('red'), dtype=float)
    z_top = float(np.percentile(pts[:, 2], 97))
    top = pts[pts[:, 2] >= z_top - 0.012]
    if len(top) < 10:
        top = pts

    x_min = float(np.percentile(top[:, 0], 1.0))
    x_max = float(np.percentile(top[:, 0], 99.0))
    tool_x = 0.5 * (x_min + (x_max - 0.2))

    handle = top[top[:, 0] < tool_x + 0.14]
    if len(handle) >= 10:
        hy_min = float(np.percentile(handle[:, 1], 1.0))
        hy_max = float(np.percentile(handle[:, 1], 99.0))
        tool_y = 0.5 * (hy_min + hy_max)
    else:
        y_min = float(np.percentile(top[:, 1], 1.0))
        y_max = float(np.percentile(top[:, 1], 99.0))
        tool_y = 0.5 * ((y_min + 0.025) + (y_max - 0.1))

    hook_pts = top[(top[:, 0] > tool_x + 0.15) & (top[:, 1] > tool_y + 0.035)]
    if len(hook_pts) >= 10 and (x_max - x_min) > 0.18:
        hx_min = float(np.percentile(hook_pts[:, 0], 2.0))
        hx_max = float(np.percentile(hook_pts[:, 0], 98.0))
        tx_hook = 0.5 * (hx_min + hx_max) - 0.175
        if abs(tx_hook - tool_x) < 0.015:
            tool_x = 0.5 * (tool_x + tx_hook)

    tool_z = float(np.median(top[:, 2]) - 0.025)

    ctx['tool_xyz'] = np.array([tool_x, tool_y, tool_z], dtype=float)
    ctx['tool_yaw'] = 0.0

    cube_res = robot.find_color('blue')
    if cube_res is not None:
        cube_xyz, cube_yaw = cube_res
        ctx['cube_xyz'] = np.array(cube_xyz, dtype=float)
        ctx['cube_yaw'] = float(cube_yaw)
    else:
        ctx['cube_xyz'] = None
        ctx['cube_yaw'] = 0.0


def grasp_tool(robot, ctx):
    tool_xyz = ctx['tool_xyz']
    tx, ty, tz = float(tool_xyz[0]), float(tool_xyz[1]), float(tool_xyz[2])
    base_x = -0.615
    base_y = 0.0

    cube_far = False
    cube_xyz = ctx.get('cube_xyz')
    if cube_xyz is not None:
        if math.hypot(float(cube_xyz[0]) - base_x, float(cube_xyz[1]) - base_y) > 0.88:
            cube_far = True

    if cube_far:
        dx_cands = (0.022, 0.025, 0.03, 0.035, 0.04, 0.05)
    else:
        dx_cands = (0.025, 0.03, 0.022, 0.035, 0.04, 0.05)

    grasp_dx = dx_cands[0]
    grasp_y = ty
    lift_z = tz + 0.10
    chosen_lift_z = lift_z
    chosen_grasp_z = tz

    robot.open()
    grasped = False
    for dx in dx_cands:
        cand_x = tx + dx
        ok_above = False
        for lz in (tz + 0.10, tz + 0.085, tz + 0.12):
            if robot.move([cand_x, grasp_y, lz], 0.0):
                chosen_lift_z = lz
                ok_above = True
                break
        if ok_above:
            for gz in (tz, tz + 0.005):
                if robot.move([cand_x, grasp_y, gz], 0.0):
                    grasp_dx = dx
                    chosen_grasp_z = gz
                    grasped = True
                    break
            if grasped:
                break
            robot.move([cand_x, grasp_y, chosen_lift_z], 0.0)

    robot.close()
    if not robot.move([tx + grasp_dx, grasp_y, chosen_lift_z], 0.0):
        chosen_lift_z = max(chosen_grasp_z + 0.075, tz + 0.08)
        robot.move([tx + grasp_dx, grasp_y, chosen_lift_z], 0.0)

    ctx['grasp_dx'] = grasp_dx
    ctx['lift_z'] = chosen_lift_z
    ctx['down_z'] = tz + 0.006
    ctx['hook_dx_inner'] = 0.15 - grasp_dx
    ctx['hook_dx_outer'] = 0.20 - grasp_dx
    ctx['curr_tcp'] = [tx + grasp_dx, grasp_y, chosen_lift_z]
    ctx['curr_yaw'] = 0.0


def hook(robot, ctx):
    base_x = -0.615
    base_y = 0.0
    cube_xyz = ctx['cube_xyz']
    cx, cy = float(cube_xyz[0]), float(cube_xyz[1])

    hook_dx_inner = ctx['hook_dx_inner']
    lift_z = ctx['lift_z']
    down_z = ctx['down_z']
    tz = float(ctx['tool_xyz'][2])
    curr_tcp = list(ctx.get('curr_tcp', [float(ctx['tool_xyz'][0]) + ctx['grasp_dx'], float(ctx['tool_xyz'][1]), lift_z]))
    curr_yaw = float(ctx.get('curr_yaw', 0.0))

    def move_via(target_xyz, target_yaw):
        if robot.move(target_xyz, target_yaw):
            return True
        mx = 0.5 * (curr_tcp[0] + target_xyz[0])
        my = 0.5 * (curr_tcp[1] + target_xyz[1])
        mz = target_xyz[2]
        myaw = curr_yaw + 0.5 * math.atan2(math.sin(target_yaw - curr_yaw), math.cos(target_yaw - curr_yaw))
        if robot.move([mx, my, mz], myaw):
            if robot.move(target_xyz, target_yaw):
                return True
            curr_tcp[0], curr_tcp[1], curr_tcp[2] = mx, my, mz
            return False
        return False

    theta = math.atan2(cy - base_y, cx - base_x)
    alpha_ref = math.atan2(0.062, max(0.03, hook_dx_inner - 0.04))
    opt_yaw = math.atan2(math.sin(theta - alpha_ref), math.cos(theta - alpha_ref))
    opt_yaw = max(-1.25, min(1.25, opt_yaw))

    yaw_cands = [0.0, opt_yaw, 0.5 * opt_yaw, 0.75 * opt_yaw]
    dy_cands = (0.062, 0.056, 0.068, 0.052, 0.074)
    margin_cands = (0.022, 0.015, 0.010)

    candidates = []
    seen = set()
    for yaw in yaw_cands:
        c = math.cos(yaw)
        s = math.sin(yaw)
        for margin in margin_cands:
            cube_lx = hook_dx_inner - 0.02 - margin
            for hook_dy in dy_cands:
                tcp_x = cx - (c * cube_lx - s * hook_dy)
                tcp_y = cy - (s * cube_lx + c * hook_dy)
                key = (round(tcp_x, 3), round(tcp_y, 3), round(yaw, 2))
                if key in seen:
                    continue
                seen.add(key)
                dist = math.hypot(tcp_x - base_x, tcp_y - base_y)
                score = dist + 0.025 * abs(yaw) + 0.25 * abs(hook_dy - 0.062) + 0.4 * max(0.0, 0.018 - margin)
                candidates.append((score, tcp_x, tcp_y, yaw, hook_dy, margin))

    candidates.sort(key=lambda item: item[0])

    chosen = None
    chosen_lift_z = lift_z
    for _, tcp_x, tcp_y, yaw, hook_dy, margin in candidates[:16]:
        ok_above = False
        for lz in (lift_z, tz + 0.085, tz + 0.078):
            if move_via([tcp_x, tcp_y, lz], yaw):
                curr_tcp = [tcp_x, tcp_y, lz]
                curr_yaw = yaw
                chosen_lift_z = lz
                ok_above = True
                break
        if ok_above:
            if robot.move([tcp_x, tcp_y, down_z], yaw):
                curr_tcp = [tcp_x, tcp_y, down_z]
                curr_yaw = yaw
                chosen = (tcp_x, tcp_y, yaw, hook_dy, margin)
                break
            robot.move([tcp_x, tcp_y, chosen_lift_z], yaw)
            curr_tcp = [tcp_x, tcp_y, chosen_lift_z]

    if chosen is None:
        _, tcp_x, tcp_y, yaw, hook_dy, margin = candidates[0]
        chosen = (tcp_x, tcp_y, yaw, hook_dy, margin)
        if robot.move([tcp_x, tcp_y, down_z], yaw):
            curr_tcp = [tcp_x, tcp_y, down_z]
            curr_yaw = yaw

    ctx['hook_x'] = chosen[0]
    ctx['hook_y'] = chosen[1]
    ctx['hook_yaw'] = chosen[2]
    ctx['hook_dy'] = chosen[3]
    ctx['hook_margin'] = chosen[4]
    ctx['lift_z'] = chosen_lift_z
    ctx['curr_tcp'] = curr_tcp
    ctx['curr_yaw'] = curr_yaw


def pull(robot, ctx):
    base_x = -0.615
    base_y = 0.0
    hook_dx_inner = ctx['hook_dx_inner']
    hook_x = ctx['hook_x']
    hook_y = ctx['hook_y']
    hook_yaw = float(ctx.get('hook_yaw', 0.0))
    hook_dy = float(ctx.get('hook_dy', 0.062))
    hook_margin = float(ctx.get('hook_margin', 0.02))
    down_z = ctx['down_z']
    lift_z = ctx['lift_z']
    tz = float(ctx['tool_xyz'][2])

    for attempt in range(3):
        c = math.cos(hook_yaw)
        s = math.sin(hook_yaw)
        dir_x = -c
        dir_y = -s

        cube_lx = hook_dx_inner - 0.02
        est_cx = hook_x + (c * cube_lx - s * hook_dy)
        est_cy = hook_y + (s * cube_lx + c * hook_dy)

        desired_dist = 0.44
        vx = est_cx - base_x
        vy = est_cy - base_y
        v_sq = vx * vx + vy * vy
        dot_vd = vx * dir_x + vy * dir_y
        t_min = max(0.0, -dot_vd)
        closest_sq = v_sq - t_min * t_min

        if closest_sq < desired_dist * desired_dist and v_sq > desired_dist * desired_dist:
            t_pull = t_min - math.sqrt(max(0.0, desired_dist * desired_dist - closest_sq))
        else:
            t_pull = t_min

        t_pull = max(0.0, t_pull)
        if dir_x < -0.1:
            t_max_x = (est_cx - (-0.25)) / (-dir_x)
            t_pull = min(t_pull, max(0.0, t_max_x))
        if abs(dir_y) > 0.3 and est_cy * dir_y < 0.0:
            t_max_y = (abs(est_cy) + 0.04) / abs(dir_y)
            t_pull = min(t_pull, max(0.0, t_max_y))

        total_dist = t_pull + hook_margin
        step_len = 0.04
        steps = max(1, int(math.ceil(total_dist / step_len)))
        curr_x = hook_x
        curr_y = hook_y

        for i in range(1, steps + 1):
            frac = i / float(steps)
            nx = hook_x + dir_x * total_dist * frac
            ny = hook_y + dir_y * total_dist * frac
            if robot.move([nx, ny, down_z], hook_yaw):
                curr_x = nx
                curr_y = ny
            else:
                hx = 0.5 * (curr_x + nx)
                hy = 0.5 * (curr_y + ny)
                if robot.move([hx, hy, down_z], hook_yaw):
                    curr_x = hx
                    curr_y = hy
                break

        lifted_z = lift_z
        if not robot.move([curr_x, curr_y, lift_z], hook_yaw):
            for lz in (tz + 0.085, tz + 0.078):
                if robot.move([curr_x, curr_y, lz], hook_yaw):
                    lifted_z = lz
                    break

        cleared_x, cleared_y = curr_x, curr_y
        clear_moves = (
            (curr_x + s * 0.13, curr_y - c * 0.13),
            (curr_x - s * 0.13, curr_y + c * 0.13),
            (curr_x - 0.12, curr_y),
            (curr_x, curr_y - 0.12),
        )
        for mx, my in clear_moves:
            if robot.move([mx, my, lifted_z], hook_yaw):
                cleared_x, cleared_y = mx, my
                break

        res = robot.find_color('blue')
        if res is None:
            robot.move([cleared_x, cleared_y, lifted_z + 0.04], hook_yaw)
            res = robot.find_color('blue')
        if res is None:
            break

        new_cube_xyz = res[0]
        ncx, ncy = float(new_cube_xyz[0]), float(new_cube_xyz[1])
        dist_from_base = math.hypot(ncx - base_x, ncy - base_y)
        if dist_from_base < 0.56 or attempt == 2:
            break

        theta = math.atan2(ncy - base_y, ncx - base_x)
        alpha_ref = math.atan2(0.062, max(0.03, hook_dx_inner - 0.04))
        opt_yaw = math.atan2(math.sin(theta - alpha_ref), math.cos(theta - alpha_ref))
        opt_yaw = max(-1.25, min(1.25, opt_yaw))

        rehook_cands = []
        for ryaw in (0.0, opt_yaw, 0.5 * opt_yaw):
            rc = math.cos(ryaw)
            rs = math.sin(ryaw)
            for rmargin in (0.022, 0.015, 0.010):
                rlx = hook_dx_inner - 0.02 - rmargin
                for rdy in (0.062, 0.056, 0.068):
                    rx = ncx - (rc * rlx - rs * rdy)
                    ry = ncy - (rs * rlx + rc * rdy)
                    dist = math.hypot(rx - base_x, ry - base_y)
                    score = dist + 0.025 * abs(ryaw) + 0.25 * abs(rdy - 0.062) + 0.4 * max(0.0, 0.018 - rmargin)
                    rehook_cands.append((score, rx, ry, ryaw, rdy, rmargin))

        rehook_cands.sort(key=lambda item: item[0])
        rehooked = False
        for _, rx, ry, ryaw, rdy, rmargin in rehook_cands[:10]:
            ok_above = robot.move([rx, ry, lift_z], ryaw)
            if not ok_above:
                mx = 0.5 * (cleared_x + rx)
                my = 0.5 * (cleared_y + ry)
                myaw = hook_yaw + 0.5 * math.atan2(math.sin(ryaw - hook_yaw), math.cos(ryaw - hook_yaw))
                if robot.move([mx, my, lift_z], myaw) and robot.move([rx, ry, lift_z], ryaw):
                    ok_above = True
            if ok_above:
                if robot.move([rx, ry, down_z], ryaw):
                    hook_x, hook_y, hook_yaw, hook_dy, hook_margin = rx, ry, ryaw, rdy, rmargin
                    rehooked = True
                    break
                robot.move([rx, ry, lift_z], ryaw)
        if not rehooked:
            break