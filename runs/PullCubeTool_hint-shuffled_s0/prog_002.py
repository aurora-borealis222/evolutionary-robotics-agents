def hook_pose_for(cx, cy, cube_yaw, grasp_dx, hook_dy, margin, yaw):
    ang = yaw - cube_yaw
    half_ext = 0.02 * (abs(math.cos(ang)) + abs(math.sin(ang)))
    rx = 0.15 - half_ext - margin - grasp_dx
    ry = hook_dy
    c = math.cos(yaw)
    s = math.sin(yaw)
    tx = cx - (rx * c - ry * s)
    ty = cy - (rx * s + ry * c)
    return tx, ty, rx, ry


def move_via(robot, target_xyz, target_yaw, curr_xyz, curr_yaw, max_steps=3):
    tx, ty, tz = float(target_xyz[0]), float(target_xyz[1]), float(target_xyz[2])
    if robot.move([tx, ty, tz], target_yaw):
        return True, [tx, ty, tz], target_yaw

    p0 = np.asarray(curr_xyz, dtype=float)
    p1 = np.array([tx, ty, tz], dtype=float)
    dist = float(np.linalg.norm(p1 - p0))
    dyaw = abs(target_yaw - curr_yaw)
    if dist < 0.025 and dyaw < 0.05:
        return False, p0.tolist(), curr_yaw

    for n_steps in range(2, max_steps + 1):
        start_p = p0.copy()
        start_y = curr_yaw
        ok = True
        for i in range(1, n_steps + 1):
            t = i / float(n_steps)
            mid_p = start_p + (p1 - start_p) * t
            mid_y = start_y + (target_yaw - start_y) * t
            if robot.move(mid_p.tolist(), mid_y):
                p0 = mid_p
                curr_yaw = mid_y
            else:
                ok = False
                break
        if ok:
            return True, [tx, ty, tz], target_yaw

    return False, p0.tolist(), curr_yaw


def perceive(robot, ctx):
    pts = robot.color_points('red')
    pts = np.asarray(pts, dtype=float) if pts is not None else np.zeros((0, 3), dtype=float)

    if len(pts) >= 10:
        z_top = float(np.percentile(pts[:, 2], 98))
        top = pts[pts[:, 2] >= z_top - 0.010]
        if len(top) < 10:
            top = pts[pts[:, 2] >= z_top - 0.018]
        if len(top) < 10:
            top = pts

        x_min = float(np.percentile(top[:, 0], 0.5))
        x_max = float(np.percentile(top[:, 0], 99.5))
        tool_x = 0.5 * (x_min + (x_max - 0.2))

        handle = top[top[:, 0] < tool_x + 0.14]
        if len(handle) >= 10:
            hy_min = float(np.percentile(handle[:, 1], 1.0))
            hy_max = float(np.percentile(handle[:, 1], 99.0))
            tool_y = 0.5 * (hy_min + hy_max)
        else:
            y_min = float(np.percentile(top[:, 1], 0.5))
            y_max = float(np.percentile(top[:, 1], 99.5))
            tool_y = 0.5 * ((y_min + 0.025) + (y_max - 0.1))

        tool_z = float(np.median(top[:, 2]) - 0.025)
    else:
        res = robot.find_color('red')
        if res is not None:
            tool_x, tool_y, tool_z = float(res[0][0]), float(res[0][1]), float(res[0][2])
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

    if cube_dist > 0.78:
        dx_cands = (0.018, 0.022, 0.015, 0.028, 0.035)
    else:
        dx_cands = (0.025, 0.020, 0.030, 0.018, 0.038)

    grasp_dx = dx_cands[0]
    grasp_y = ty
    grasp_z = tz
    approach_z = tz + 0.090
    lift_z = tz + 0.075

    robot.open()
    grasped = False
    for dx in dx_cands:
        cand_x = tx + dx
        for az in (approach_z, tz + 0.110, tz + 0.070):
            if robot.move([cand_x, grasp_y, az], 0.0):
                if robot.move([cand_x, grasp_y, grasp_z], 0.0):
                    grasp_dx = dx
                    approach_z = az
                    grasped = True
                    break
                robot.move([cand_x, grasp_y, az], 0.0)
        if grasped:
            break

    robot.close()
    curr_z = grasp_z
    for lz in (lift_z, tz + 0.065, tz + 0.095, tz + 0.055):
        if robot.move([tx + grasp_dx, grasp_y, lz], 0.0):
            curr_z = lz
            lift_z = lz
            break

    ctx['grasp_dx'] = grasp_dx
    ctx['lift_z'] = lift_z
    ctx['hook_dx_inner'] = 0.15 - grasp_dx
    ctx['hook_dx_outer'] = 0.20 - grasp_dx
    ctx['hook_dy'] = 0.060
    ctx['down_z'] = tz + 0.008
    ctx['tcp_xyz'] = [tx + grasp_dx, grasp_y, curr_z]
    ctx['tcp_yaw'] = 0.0


def hook(robot, ctx):
    base_x = -0.615
    base_y = 0.0
    cube_xyz = ctx['cube_xyz']
    cx, cy, cz = float(cube_xyz[0]), float(cube_xyz[1]), float(cube_xyz[2])
    cube_yaw = float(ctx.get('cube_yaw', 0.0))

    grasp_dx = float(ctx['grasp_dx'])
    tz = float(ctx['tool_xyz'][2])
    lift_z = float(ctx['lift_z'])
    down_z = float(ctx['down_z'])
    curr_xyz = list(ctx.get('tcp_xyz', [float(ctx['tool_xyz'][0]) + grasp_dx, float(ctx['tool_xyz'][1]), lift_z]))
    curr_yaw = float(ctx.get('tcp_yaw', 0.0))

    cube_top = cz + 0.02
    lz_min = max(tz + 0.048, cube_top + 0.032)
    lz_cands = []
    for lz in (lift_z, max(lz_min, tz + 0.065), max(lz_min, tz + 0.055), tz + 0.090, lz_min):
        if all(abs(lz - prev) > 0.008 for prev in lz_cands):
            lz_cands.append(lz)

    down_cands = (down_z, tz + 0.013, tz + 0.018)

    if cy >= 0.0:
        dy_zero = (0.065, 0.075, 0.055)
    else:
        dy_zero = (0.052, 0.046, 0.062)

    straight_cands = []
    for dy in dy_zero:
        for margin in (0.022, 0.014, 0.006):
            hx, hy, rx, ry = hook_pose_for(cx, cy, cube_yaw, grasp_dx, dy, margin, 0.0)
            dist = math.hypot(hx - base_x, hy - base_y)
            straight_cands.append((dist, hx, hy, 0.0, dy, margin))
    straight_cands.sort(key=lambda item: (item[0], -item[5]))

    found = False
    hook_x, hook_y, hook_yaw, hook_dy = None, None, 0.0, float(ctx['hook_dy'])
    chosen_lift_z = lift_z
    chosen_down_z = down_z

    # Stage 1: Straight orientation (yaw=0.0) direct move
    for dist, hx, hy, yaw, dy, margin in straight_cands:
        for lz in lz_cands[:3]:
            if robot.move([hx, hy, lz], yaw):
                curr_xyz = [hx, hy, lz]
                curr_yaw = yaw
                for dz in down_cands:
                    if robot.move([hx, hy, dz], yaw):
                        hook_x, hook_y, hook_yaw, hook_dy = hx, hy, yaw, dy
                        chosen_lift_z = lz
                        chosen_down_z = dz
                        curr_xyz = [hx, hy, dz]
                        found = True
                        break
                if found:
                    break
        if found:
            break

    # Stage 2: Straight orientation (yaw=0.0) with waypoint interpolation
    if not found:
        for dist, hx, hy, yaw, dy, margin in straight_cands[:4]:
            for lz in lz_cands:
                ok, curr_xyz, curr_yaw = move_via(robot, [hx, hy, lz], yaw, curr_xyz, curr_yaw, max_steps=3)
                if ok:
                    for dz in down_cands:
                        if robot.move([hx, hy, dz], yaw):
                            hook_x, hook_y, hook_yaw, hook_dy = hx, hy, yaw, dy
                            chosen_lift_z = lz
                            chosen_down_z = dz
                            curr_xyz = [hx, hy, dz]
                            found = True
                            break
                    if found:
                        break
            if found:
                break

    # Stage 3: Radially aligned tool yaw to maximize reach from robot base
    if not found:
        theta_c = math.atan2(cy - base_y, cx - base_x)
        rot_cands = []
        for dy in (0.068, 0.078, 0.056):
            for margin in (0.020, 0.012, 0.005):
                alpha = math.atan2(dy, max(0.05, 0.15 - 0.025 - margin - grasp_dx))
                yaw_opt = theta_c - alpha
                for yaw_scale in (1.0, 0.6):
                    yaw = max(-0.90, min(0.90, yaw_opt * yaw_scale))
                    hx, hy, rx, ry = hook_pose_for(cx, cy, cube_yaw, grasp_dx, dy, margin, yaw)
                    dist = math.hypot(hx - base_x, hy - base_y)
                    rot_cands.append((dist, hx, hy, yaw, dy, margin))
        rot_cands.sort(key=lambda item: (item[0], -item[5]))

        # First move to a comfortable height near base with rotated yaw to ease screw planning
        for dist, hx, hy, yaw, dy, margin in rot_cands[:10]:
            for lz in lz_cands:
                ok, curr_xyz, curr_yaw = move_via(robot, [hx, hy, lz], yaw, curr_xyz, curr_yaw, max_steps=3)
                if ok:
                    for dz in down_cands:
                        if robot.move([hx, hy, dz], yaw):
                            hook_x, hook_y, hook_yaw, hook_dy = hx, hy, yaw, dy
                            chosen_lift_z = lz
                            chosen_down_z = dz
                            curr_xyz = [hx, hy, dz]
                            found = True
                            break
                    if found:
                        break
            if found:
                break

    # Stage 4: Go around the cube on the -y side at low height to avoid lifting high
    if not found:
        best_dist, hx, hy, yaw, dy, margin = straight_cands[0]
        side_y = cy - 0.14
        for dz in down_cands:
            ok1, curr_xyz, curr_yaw = move_via(robot, [hx, side_y, dz], yaw, curr_xyz, curr_yaw, max_steps=3)
            if ok1:
                ok2, curr_xyz, curr_yaw = move_via(robot, [hx, hy, dz], yaw, curr_xyz, curr_yaw, max_steps=2)
                if ok2:
                    hook_x, hook_y, hook_yaw, hook_dy = hx, hy, yaw, dy
                    chosen_down_z = dz
                    found = True
                    break

    if not found:
        best_dist, hx, hy, yaw, dy, margin = straight_cands[0]
        hook_x, hook_y, hook_yaw, hook_dy = hx, hy, yaw, dy
        robot.move([hook_x, hook_y, chosen_down_z], hook_yaw)
        curr_xyz = [hook_x, hook_y, chosen_down_z]
        curr_yaw = hook_yaw

    ctx['hook_x'] = hook_x
    ctx['hook_y'] = hook_y
    ctx['hook_yaw'] = hook_yaw
    ctx['hook_dy'] = hook_dy
    ctx['lift_z'] = chosen_lift_z
    ctx['down_z'] = chosen_down_z
    ctx['tcp_xyz'] = curr_xyz
    ctx['tcp_yaw'] = curr_yaw


def pull(robot, ctx):
    base_x = -0.615
    base_y = 0.0
    grasp_dx = float(ctx['grasp_dx'])
    hook_dx_inner = float(ctx['hook_dx_inner'])
    hook_x = float(ctx['hook_x'])
    hook_y = float(ctx['hook_y'])
    hook_yaw = float(ctx.get('hook_yaw', 0.0))
    hook_dy = float(ctx['hook_dy'])
    down_z = float(ctx['down_z'])
    lift_z = float(ctx['lift_z'])
    cube_yaw = float(ctx.get('cube_yaw', 0.0))

    for attempt in range(3):
        c_yaw = math.cos(hook_yaw)
        s_yaw = math.sin(hook_yaw)

        if abs(hook_yaw) < 0.05:
            ux = -1.0
            uy = 0.0
        else:
            # Pull mainly along -x_t with slight +y_t bias so cube stays pressed into the inner corner
            ux = -c_yaw - 0.12 * s_yaw
            uy = -s_yaw + 0.12 * c_yaw
            norm = math.hypot(ux, uy)
            ux /= norm
            uy /= norm

        curr_x = hook_x
        curr_y = hook_y
        step_size = 0.045
        max_pull = 0.50
        pulled = 0.0
        rx_est = 0.15 - 0.025 - grasp_dx
        ry_est = hook_dy

        while pulled < max_pull:
            est_cx = curr_x + rx_est * c_yaw - ry_est * s_yaw
            est_cy = curr_y + rx_est * s_yaw + ry_est * c_yaw
            est_dist = math.hypot(est_cx - base_x, est_cy - base_y)
            if est_dist <= 0.44 or curr_x <= -0.35:
                break

            remain = min(step_size, max_pull - pulled)
            nx = curr_x + ux * remain
            ny = curr_y + uy * remain
            if robot.move([nx, ny, down_z], hook_yaw):
                curr_x, curr_y = nx, ny
                pulled += remain
            else:
                half = 0.5 * remain
                mx = curr_x + ux * half
                my = curr_y + uy * half
                if robot.move([mx, my, down_z], hook_yaw):
                    curr_x, curr_y = mx, my
                    pulled += half
                else:
                    break

        robot.move([curr_x, curr_y, lift_z], hook_yaw)
        clear_x = curr_x + 0.10 * s_yaw
        clear_y = curr_y - 0.10 * c_yaw
        robot.move([clear_x, clear_y, lift_z], hook_yaw)

        res = robot.find_color('blue')
        if res is None:
            break
        new_cube_xyz, new_cube_yaw = res
        ncx, ncy = float(new_cube_xyz[0]), float(new_cube_xyz[1])
        dist_from_base = math.hypot(ncx - base_x, ncy - base_y)
        if dist_from_base < 0.55 or attempt == 2:
            break

        curr_xyz = [clear_x, clear_y, lift_z]
        curr_yaw = hook_yaw
        rehooked = False
        new_dy = 0.060 if ncy >= 0.0 else 0.052
        for margin in (0.022, 0.014, 0.006):
            cand_x, cand_y, rx, ry = hook_pose_for(ncx, ncy, float(new_cube_yaw), grasp_dx, new_dy, margin, 0.0)
            ok, curr_xyz, curr_yaw = move_via(robot, [cand_x, cand_y, lift_z], 0.0, curr_xyz, curr_yaw, max_steps=3)
            if ok and robot.move([cand_x, cand_y, down_z], 0.0):
                hook_x, hook_y, hook_yaw, hook_dy = cand_x, cand_y, 0.0, new_dy
                cube_yaw = float(new_cube_yaw)
                rehooked = True
                break
        if not rehooked:
            break
        ctx['tcp_xyz'] = [hook_x, hook_y, down_z]
        ctx['tcp_yaw'] = hook_yaw
        ctx['hook_dx_inner'] = 0.15 - grasp_dx
        if hook_dx_inner < 0.0:
            break
        ctx['cube_yaw'] = cube_yaw