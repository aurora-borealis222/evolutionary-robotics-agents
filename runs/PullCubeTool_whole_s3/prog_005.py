def perceive(robot, ctx):
    pts = robot.color_points('red')
    pts = np.asarray(pts, dtype=float)
    if pts.ndim == 2 and len(pts) >= 20:
        valid = (pts[:, 2] >= 0.005) & (pts[:, 2] <= 0.10)
        if int(np.sum(valid)) >= 20:
            pts = pts[valid]

        z_top = float(np.percentile(pts[:, 2], 97))
        top = pts[pts[:, 2] >= z_top - 0.012]
        if len(top) < 15:
            top = pts

        x_min = float(np.percentile(top[:, 0], 0.5))
        x_max = float(np.percentile(top[:, 0], 99.5))
        tool_x = 0.5 * (x_min + (x_max - 0.20))

        handle = top[top[:, 0] < tool_x + 0.14]
        if len(handle) >= 10:
            hy_min = float(np.percentile(handle[:, 1], 1.0))
            hy_max = float(np.percentile(handle[:, 1], 99.0))
            tool_y = 0.5 * (hy_min + hy_max)
        else:
            y_min = float(np.percentile(top[:, 1], 0.5))
            y_max = float(np.percentile(top[:, 1], 99.5))
            tool_y = 0.5 * ((y_min + 0.025) + (y_max - 0.10))

        top_tight = pts[pts[:, 2] >= z_top - 0.008]
        if len(top_tight) >= 10:
            tool_z = float(np.median(top_tight[:, 2]) - 0.025)
        else:
            tool_z = float(z_top - 0.025)
    else:
        res = robot.find_color('red')
        if res is not None:
            tool_x = float(res[0][0]) - 0.10
            tool_y = float(res[0][1])
            tool_z = 0.025
        else:
            tool_x, tool_y, tool_z = 0.0, 0.0, 0.025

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
    cube_xyz = ctx.get('cube_xyz')
    if cube_xyz is not None:
        cube_dist = math.hypot(float(cube_xyz[0]) - base_x, float(cube_xyz[1]) - base_y)
    else:
        cube_dist = 0.85

    if cube_dist > 0.82:
        dx_cands = (0.016, 0.020, 0.026, 0.035)
    else:
        dx_cands = (0.022, 0.028, 0.035, 0.045)

    grasp_dx = dx_cands[0]
    grasp_y = ty
    grasp_z = min(max(tz, 0.020), 0.032)
    lift_z = tz + 0.10

    robot.open()
    for dx in dx_cands:
        cand_x = tx + dx
        if robot.move([cand_x, grasp_y, lift_z], 0.0):
            if robot.move([cand_x, grasp_y, grasp_z], 0.0):
                grasp_dx = dx
                break
            robot.move([cand_x, grasp_y, lift_z], 0.0)
    robot.close()
    robot.move([tx + grasp_dx, grasp_y, lift_z], 0.0)

    ctx['grasp_dx'] = grasp_dx
    ctx['grasp_x'] = tx + grasp_dx
    ctx['grasp_y'] = grasp_y
    ctx['lift_z'] = lift_z
    ctx['hook_dx_inner'] = 0.15 - grasp_dx
    ctx['hook_dx_outer'] = 0.20 - grasp_dx
    ctx['hook_dy'] = 0.060
    ctx['down_z'] = grasp_z + 0.008


def hook(robot, ctx):
    cube_xyz = ctx['cube_xyz']
    cx, cy = float(cube_xyz[0]), float(cube_xyz[1])

    hook_dx_inner = ctx['hook_dx_inner']
    lift_z = ctx['lift_z']
    down_z = ctx['down_z']
    tz = float(ctx['tool_xyz'][2])
    gx = float(ctx.get('grasp_x', float(ctx['tool_xyz'][0]) + ctx['grasp_dx']))
    gy = float(ctx.get('grasp_y', float(ctx['tool_xyz'][1])))

    if cy >= 0.0:
        dy_cands = (0.062, 0.070, 0.054)
    else:
        dy_cands = (0.056, 0.049, 0.064)

    hook_x = None
    hook_y = cy - dy_cands[0]
    chosen_dy = dy_cands[0]
    chosen_yaw = 0.0
    chosen_lift_z = lift_z
    chosen_down_z = down_z

    # Phase 1: yaw = 0.0 with primary hook_dy
    first_try = True
    for margin in (0.025, 0.016, 0.008):
        cand_x = cx + 0.02 + margin - hook_dx_inner
        cand_y = cy - dy_cands[0]
        ok_lift = False
        for lz in (lift_z, tz + 0.068):
            if robot.move([cand_x, cand_y, lz], 0.0):
                chosen_lift_z = lz
                ok_lift = True
                break
        if not ok_lift and first_try:
            first_try = False
            mid_x = 0.5 * (gx + cand_x)
            mid_y = 0.5 * (gy + cand_y)
            if robot.move([mid_x, mid_y, lift_z], 0.0):
                if robot.move([cand_x, cand_y, lift_z], 0.0):
                    chosen_lift_z = lift_z
                    ok_lift = True
        first_try = False
        if ok_lift:
            for dz in (down_z, down_z + 0.006):
                if robot.move([cand_x, cand_y, dz], 0.0):
                    hook_x = cand_x
                    hook_y = cand_y
                    chosen_dy = dy_cands[0]
                    chosen_down_z = dz
                    break
            if hook_x is not None:
                break
            robot.move([cand_x, cand_y, chosen_lift_z], 0.0)

    # Phase 1b: alternate hook_dy offsets at yaw = 0.0
    if hook_x is None:
        for dy in dy_cands[1:]:
            cand_y = cy - dy
            for margin in (0.022, 0.012):
                cand_x = cx + 0.02 + margin - hook_dx_inner
                if robot.move([cand_x, cand_y, lift_z], 0.0):
                    if robot.move([cand_x, cand_y, down_z], 0.0):
                        hook_x = cand_x
                        hook_y = cand_y
                        chosen_dy = dy
                        chosen_lift_z = lift_z
                        chosen_down_z = down_z
                        break
                    robot.move([cand_x, cand_y, lift_z], 0.0)
            if hook_x is not None:
                break

    # Phase 2: slight negative yaw extends +x reach and reduces |y| when cy < 0
    if hook_x is None:
        v_center = 0.060
        for theta in (-0.22, -0.32):
            cos_t = math.cos(theta)
            sin_t = math.sin(theta)
            extra_x = 0.02 * abs(math.tan(theta))
            for margin in (0.022, 0.012):
                hx = cx + 0.02 + margin + extra_x
                hy = cy
                cand_x = hx - (hook_dx_inner * cos_t - v_center * sin_t)
                cand_y = hy - (hook_dx_inner * sin_t + v_center * cos_t)
                ok_lift = False
                for lz in (lift_z, tz + 0.070):
                    if robot.move([cand_x, cand_y, lz], theta):
                        chosen_lift_z = lz
                        ok_lift = True
                        break
                if ok_lift:
                    if robot.move([cand_x, cand_y, down_z], theta):
                        hook_x = cand_x
                        hook_y = cand_y
                        chosen_dy = v_center
                        chosen_yaw = theta
                        chosen_down_z = down_z
                        break
                    robot.move([cand_x, cand_y, chosen_lift_z], theta)
            if hook_x is not None:
                break

    if hook_x is None:
        hook_x = cx + 0.02 + 0.018 - hook_dx_inner
        hook_y = cy - dy_cands[0]
        robot.move([hook_x, hook_y, down_z], 0.0)

    ctx['hook_x'] = hook_x
    ctx['hook_y'] = hook_y
    ctx['hook_dy'] = chosen_dy
    ctx['hook_yaw'] = chosen_yaw
    ctx['lift_z'] = chosen_lift_z
    ctx['down_z'] = chosen_down_z


def pull(robot, ctx):
    base_x = -0.615
    base_y = 0.0
    hook_dx_inner = ctx['hook_dx_inner']
    hook_x = ctx['hook_x']
    hook_y = ctx['hook_y']
    hook_dy = ctx['hook_dy']
    hook_yaw = ctx.get('hook_yaw', 0.0)
    down_z = ctx['down_z']
    lift_z = ctx['lift_z']

    for attempt in range(3):
        cos_t = math.cos(hook_yaw)
        sin_t = math.sin(hook_yaw)
        dir_x = -cos_t
        dir_y = -sin_t

        est_cx = hook_x + hook_dx_inner * cos_t - hook_dy * sin_t - 0.02
        est_cy = hook_y + hook_dx_inner * sin_t + hook_dy * cos_t

        curr_x = hook_x
        curr_y = hook_y
        curr_z = down_z
        step = 0.05
        max_pull = 0.70
        pulled = 0.0

        while pulled < max_pull:
            cur_est_cx = est_cx + pulled * dir_x
            cur_est_cy = est_cy + pulled * dir_y
            cur_dist = math.hypot(cur_est_cx - base_x, cur_est_cy - base_y)
            if cur_dist <= 0.44 or cur_est_cx <= -0.22 or curr_x <= -0.35:
                break

            next_s = min(pulled + step, max_pull)
            nx = hook_x + next_s * dir_x
            ny = hook_y + next_s * dir_y
            if nx < -0.35:
                if abs(dir_x) > 1e-6:
                    next_s = (-0.35 - hook_x) / dir_x
                    nx = -0.35
                    ny = hook_y + next_s * dir_y
                else:
                    break
            if next_s <= pulled + 1e-4:
                break

            if robot.move([nx, ny, curr_z], hook_yaw):
                curr_x = nx
                curr_y = ny
                pulled = next_s
            else:
                half_s = 0.5 * (pulled + next_s)
                hx = hook_x + half_s * dir_x
                hy = hook_y + half_s * dir_y
                if robot.move([hx, hy, curr_z], hook_yaw):
                    curr_x = hx
                    curr_y = hy
                    pulled = half_s
                elif curr_z < down_z + 0.005 and robot.move([nx, ny, down_z + 0.005], hook_yaw):
                    curr_x = nx
                    curr_y = ny
                    curr_z = down_z + 0.005
                    pulled = next_s
                else:
                    break

        robot.move([curr_x, curr_y, lift_z], hook_yaw)
        clear_dy = -0.10 if curr_y > -0.15 else 0.10
        if not robot.move([curr_x, curr_y + clear_dy, lift_z], hook_yaw):
            robot.move([curr_x, curr_y, lift_z + 0.05], hook_yaw)

        res = robot.find_color('blue')
        if res is None:
            robot.move([curr_x, curr_y + clear_dy, lift_z + 0.05], hook_yaw)
            res = robot.find_color('blue')
            if res is None:
                break

        new_cube_xyz = res[0]
        ncx, ncy = float(new_cube_xyz[0]), float(new_cube_xyz[1])
        dist_from_base = math.hypot(ncx - base_x, ncy - base_y)
        if dist_from_base < 0.54 or attempt == 2:
            break

        hook_yaw = 0.0
        hook_dy = 0.060 if ncy >= 0.0 else 0.056
        hook_y = ncy - hook_dy
        rehooked = False
        for margin in (0.025, 0.015, 0.008):
            cand_x = ncx + 0.02 + margin - hook_dx_inner
            if robot.move([cand_x, hook_y, lift_z], 0.0):
                if robot.move([cand_x, hook_y, down_z], 0.0):
                    hook_x = cand_x
                    rehooked = True
                    break
                robot.move([cand_x, hook_y, lift_z], 0.0)
        if not rehooked:
            break