def perceive(robot, ctx):
    pts = robot.color_points('red')
    pts = np.asarray(pts, dtype=float)
    z_top = float(np.percentile(pts[:, 2], 98))
    top = pts[pts[:, 2] >= z_top - 0.012]
    if len(top) < 10:
        top = pts[pts[:, 2] >= z_top - 0.02]
    if len(top) < 10:
        top = pts

    x_min = float(np.percentile(top[:, 0], 0.5))
    x_max = float(np.percentile(top[:, 0], 99.5))
    tool_x = 0.5 * (x_min + (x_max - 0.2))

    handle = top[top[:, 0] < tool_x + 0.12]
    if len(handle) < 10:
        handle = top[top[:, 0] < tool_x + 0.135]
    if len(handle) >= 10:
        hy_min = float(np.percentile(handle[:, 1], 1.0))
        hy_max = float(np.percentile(handle[:, 1], 99.0))
        if 0.02 < (hy_max - hy_min) < 0.075:
            tool_y = 0.5 * (hy_min + hy_max)
        else:
            y_min = float(np.percentile(top[:, 1], 0.5))
            y_max = float(np.percentile(top[:, 1], 99.5))
            tool_y = 0.5 * ((y_min + 0.025) + (y_max - 0.1))
    else:
        y_min = float(np.percentile(top[:, 1], 0.5))
        y_max = float(np.percentile(top[:, 1], 99.5))
        tool_y = 0.5 * ((y_min + 0.025) + (y_max - 0.1))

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

    grasp_dx = 0.035
    grasp_dy_off = 0.0
    grasp_y = ty
    grasp_z = tz
    grasp_yaw = 0.0
    chosen_lift_z = tz + 0.10
    grasped = False

    dx_opts = (0.035, 0.045, 0.028, 0.055, 0.07, 0.09, 0.11, 0.125)
    lz_opts = (tz + 0.10, tz + 0.08, tz + 0.12, tz + 0.065, tz + 0.15)
    gz_opts = (tz, tz + 0.005, tz + 0.010, tz + 0.015)
    yaw_opts = (0.0, math.pi, -math.pi)
    dy_off_opts = (0.0, -0.005, 0.005)

    robot.open()

    for cand_yaw in yaw_opts:
        for dy_off in dy_off_opts:
            cand_y = ty + dy_off
            for dx in dx_opts:
                cand_x = tx + dx
                if math.hypot(cand_x - base_x, cand_y - base_y) > 0.92:
                    continue
                ok_top = False
                top_z = chosen_lift_z
                for lz in lz_opts:
                    if robot.move([cand_x, cand_y, lz], cand_yaw):
                        top_z = lz
                        ok_top = True
                        break
                if not ok_top and dy_off == 0.0 and dx in (0.035, 0.045, 0.07, 0.11):
                    mid_pts = (
                        (0.5 * (-0.30 + cand_x), 0.5 * cand_y, tz + 0.16),
                        (cand_x - 0.10, cand_y, tz + 0.12),
                        (cand_x, 0.5 * cand_y, tz + 0.12),
                        (cand_x, cand_y, tz + 0.18),
                    )
                    for mx, my, mz in mid_pts:
                        if math.hypot(mx - base_x, my - base_y) > 0.92:
                            continue
                        if robot.move([mx, my, mz], cand_yaw):
                            for lz in (tz + 0.10, tz + 0.08, tz + 0.12, tz + 0.065):
                                if robot.move([cand_x, cand_y, lz], cand_yaw):
                                    top_z = lz
                                    ok_top = True
                                    break
                            if ok_top:
                                break
                if ok_top:
                    for gz in gz_opts:
                        if robot.move([cand_x, cand_y, gz], cand_yaw):
                            grasp_dx = dx
                            grasp_dy_off = dy_off
                            grasp_y = cand_y
                            grasp_z = gz
                            grasp_yaw = cand_yaw
                            chosen_lift_z = top_z
                            grasped = True
                            break
                        mid_gz = 0.5 * (top_z + gz)
                        if robot.move([cand_x, cand_y, mid_gz], cand_yaw):
                            if robot.move([cand_x, cand_y, gz], cand_yaw):
                                grasp_dx = dx
                                grasp_dy_off = dy_off
                                grasp_y = cand_y
                                grasp_z = gz
                                grasp_yaw = cand_yaw
                                chosen_lift_z = top_z
                                grasped = True
                                break
                            robot.move([cand_x, cand_y, top_z], cand_yaw)
                    if grasped:
                        break
                    robot.move([cand_x, cand_y, top_z], cand_yaw)
            if grasped:
                break
        if grasped:
            break

    robot.close()

    cur_x = tx + grasp_dx
    cur_z = grasp_z
    for lz in (chosen_lift_z, tz + 0.10, tz + 0.08, tz + 0.065):
        if robot.move([cur_x, grasp_y, lz], grasp_yaw):
            chosen_lift_z = lz
            cur_z = lz
            break
        mid_z = 0.5 * (grasp_z + lz)
        if robot.move([cur_x, grasp_y, mid_z], grasp_yaw):
            cur_z = mid_z
            if robot.move([cur_x, grasp_y, lz], grasp_yaw):
                chosen_lift_z = lz
                cur_z = lz
                break

    base_hook_dy = 0.0625 - grasp_dy_off
    ctx['grasp_dx'] = grasp_dx
    ctx['grasp_dy_off'] = grasp_dy_off
    ctx['grasp_yaw'] = grasp_yaw
    ctx['lift_z'] = chosen_lift_z
    ctx['hook_dx_inner'] = 0.15 - grasp_dx
    ctx['hook_dx_outer'] = 0.20 - grasp_dx
    ctx['base_hook_dy'] = base_hook_dy
    ctx['hook_dy'] = base_hook_dy
    ctx['down_z'] = tz + 0.006
    ctx['cur_x'] = cur_x
    ctx['cur_y'] = grasp_y
    ctx['cur_z'] = cur_z


def hook(robot, ctx):
    cube_xyz = ctx['cube_xyz']
    cx, cy = float(cube_xyz[0]), float(cube_xyz[1])

    hook_dx_inner = ctx['hook_dx_inner']
    base_hook_dy = float(ctx.get('base_hook_dy', ctx['hook_dy']))
    grasp_yaw = float(ctx.get('grasp_yaw', 0.0))
    lift_z = ctx['lift_z']
    tz = float(ctx['tool_xyz'][2])
    cur_x = float(ctx.get('cur_x', ctx['tool_xyz'][0] + ctx['grasp_dx']))
    cur_y = float(ctx.get('cur_y', ctx['tool_xyz'][1]))

    hook_x = None
    hook_y = cy - base_hook_dy
    chosen_dy = base_hook_dy
    chosen_lift_z = lift_z
    chosen_down_z = tz + 0.006

    lz_opts = (lift_z, tz + 0.10, tz + 0.08, tz + 0.065)
    dz_opts = (tz + 0.006, tz + 0.010, tz + 0.014)
    dy_opts = (
        base_hook_dy,
        base_hook_dy - 0.0065,
        base_hook_dy + 0.0055,
        base_hook_dy - 0.0125,
    )
    margins = (0.028, 0.022, 0.016, 0.010, 0.005)

    for hdy in dy_opts:
        cand_y = cy - hdy
        for margin in margins:
            cand_x = cx + 0.02 + margin - hook_dx_inner
            ok_lift = False
            for lz in lz_opts:
                if robot.move([cand_x, cand_y, lz], grasp_yaw):
                    chosen_lift_z = lz
                    cur_x = cand_x
                    cur_y = cand_y
                    ok_lift = True
                    break
                mid_x = 0.5 * (cur_x + cand_x)
                mid_y = 0.5 * (cur_y + cand_y)
                if robot.move([mid_x, mid_y, lz], grasp_yaw):
                    cur_x = mid_x
                    cur_y = mid_y
                    if robot.move([cand_x, cand_y, lz], grasp_yaw):
                        chosen_lift_z = lz
                        cur_x = cand_x
                        cur_y = cand_y
                        ok_lift = True
                        break
            if ok_lift:
                ok_down = False
                for dz in dz_opts:
                    if robot.move([cand_x, cand_y, dz], grasp_yaw):
                        hook_x = cand_x
                        hook_y = cand_y
                        chosen_dy = hdy
                        chosen_down_z = dz
                        ok_down = True
                        break
                if ok_down:
                    break
                robot.move([cand_x, cand_y, chosen_lift_z], grasp_yaw)
        if hook_x is not None:
            break

    if hook_x is None:
        hook_x = cx + 0.02 + 0.016 - hook_dx_inner
        hook_y = cy - base_hook_dy
        robot.move([hook_x, hook_y, chosen_down_z], grasp_yaw)

    ctx['hook_x'] = hook_x
    ctx['hook_y'] = hook_y
    ctx['hook_dy'] = chosen_dy
    ctx['down_z'] = chosen_down_z
    ctx['lift_z'] = chosen_lift_z
    ctx['cur_x'] = hook_x
    ctx['cur_y'] = hook_y
    ctx['cur_z'] = chosen_down_z


def pull(robot, ctx):
    base_x = -0.615
    base_y = 0.0
    hook_dx_inner = ctx['hook_dx_inner']
    base_hook_dy = float(ctx.get('base_hook_dy', ctx['hook_dy']))
    grasp_yaw = float(ctx.get('grasp_yaw', 0.0))
    curr_x = float(ctx['hook_x'])
    curr_y = float(ctx['hook_y'])
    curr_z = float(ctx['down_z'])
    lift_z = float(ctx['lift_z'])
    hook_dy = float(ctx['hook_dy'])
    tz = float(ctx['tool_xyz'][2])

    prev_cx = float(ctx['cube_xyz'][0]) if ctx.get('cube_xyz') is not None else None
    prev_cy = float(ctx['cube_xyz'][1]) if ctx.get('cube_xyz') is not None else None

    for attempt in range(3):
        est_cy = curr_y + hook_dy
        dy_base = abs(est_cy - base_y)
        if dy_base < 0.48:
            target_cx = base_x + math.sqrt(0.48 * 0.48 - dy_base * dy_base)
            min_cx = -0.32
        elif dy_base < 0.55:
            target_cx = base_x + math.sqrt(0.56 * 0.56 - dy_base * dy_base)
            min_cx = -0.45
        else:
            target_cx = base_x + 0.12
            min_cx = -0.45
        target_cx = max(target_cx, min_cx)
        target_x = target_cx + 0.02 - hook_dx_inner
        if target_x > curr_x:
            target_x = curr_x

        step_size = 0.04
        while curr_x - target_x > 0.004:
            nx = max(target_x, curr_x - step_size)
            if robot.move([nx, curr_y, curr_z], grasp_yaw):
                curr_x = nx
                continue
            mx = 0.5 * (curr_x + nx)
            if robot.move([mx, curr_y, curr_z], grasp_yaw):
                curr_x = mx
                continue
            moved_alt = False
            if curr_z < tz + 0.015:
                az = curr_z + 0.006
                if robot.move([nx, curr_y, az], grasp_yaw):
                    curr_x = nx
                    curr_z = az
                    moved_alt = True
                elif robot.move([mx, curr_y, az], grasp_yaw):
                    curr_x = mx
                    curr_z = az
                    moved_alt = True
            if moved_alt:
                continue
            sx = max(target_x, curr_x - 0.015)
            if sx < curr_x - 0.002 and robot.move([sx, curr_y, curr_z], grasp_yaw):
                curr_x = sx
                continue
            break

        est_cx = curr_x + hook_dx_inner - 0.02
        est_cy = curr_y + hook_dy
        est_dist = math.hypot(est_cx - base_x, est_cy - base_y)
        if est_dist >= 0.53 and est_cy < -0.05:
            needed_dy = min(-est_cy, 0.25)
            target_y = curr_y + 0.0175 + needed_dy
            while target_y - curr_y > 0.004:
                ny = min(target_y, curr_y + 0.03)
                if robot.move([curr_x, ny, curr_z], grasp_yaw):
                    curr_y = ny
                    continue
                my = 0.5 * (curr_y + ny)
                if robot.move([curr_x, my, curr_z], grasp_yaw):
                    curr_y = my
                    continue
                break

        park_z = curr_z
        for lz in (lift_z, curr_z + 0.07, curr_z + 0.05):
            if robot.move([curr_x, curr_y, lz], grasp_yaw):
                park_z = lz
                break

        cleared = False
        for lz in (park_z, park_z + 0.03):
            for dy_clr in (0.10, 0.07):
                if robot.move([curr_x, curr_y - dy_clr, lz], grasp_yaw):
                    curr_y = curr_y - dy_clr
                    park_z = lz
                    cleared = True
                    break
            if cleared:
                break
        curr_z = park_z

        res = robot.find_color('blue')
        if res is None:
            break
        new_cube_xyz = res[0]
        ncx, ncy = float(new_cube_xyz[0]), float(new_cube_xyz[1])
        dist_from_base = math.hypot(ncx - base_x, ncy - base_y)
        if dist_from_base < 0.54 or attempt == 2:
            break

        barely_moved = (
            prev_cx is not None
            and abs(ncx - prev_cx) < 0.025
            and abs(ncy - prev_cy) < 0.025
        )
        prev_cx = ncx
        prev_cy = ncy

        if barely_moved:
            margins = (0.018, 0.012, 0.008, 0.025)
            dz_opts = (tz + 0.004, tz + 0.008, tz + 0.012)
        else:
            margins = (0.028, 0.022, 0.016, 0.010, 0.005)
            dz_opts = (tz + 0.006, tz + 0.010, tz + 0.014)

        rehooked = False
        dy_opts = (
            base_hook_dy,
            base_hook_dy - 0.0065,
            base_hook_dy + 0.0055,
            base_hook_dy - 0.0125,
        )
        for hdy in dy_opts:
            cand_y = ncy - hdy
            for margin in margins:
                cand_x = ncx + 0.02 + margin - hook_dx_inner
                ok_lift = False
                for lz in (lift_z, tz + 0.08, tz + 0.065):
                    if robot.move([cand_x, cand_y, lz], grasp_yaw):
                        curr_x = cand_x
                        curr_y = cand_y
                        curr_z = lz
                        lift_z = lz
                        ok_lift = True
                        break
                    mid_x = 0.5 * (curr_x + cand_x)
                    mid_y = 0.5 * (curr_y + cand_y)
                    if robot.move([mid_x, mid_y, lz], grasp_yaw):
                        curr_x = mid_x
                        curr_y = mid_y
                        curr_z = lz
                        if robot.move([cand_x, cand_y, lz], grasp_yaw):
                            curr_x = cand_x
                            curr_y = cand_y
                            curr_z = lz
                            lift_z = lz
                            ok_lift = True
                            break
                if ok_lift:
                    for dz in dz_opts:
                        if robot.move([cand_x, cand_y, dz], grasp_yaw):
                            curr_x = cand_x
                            curr_y = cand_y
                            curr_z = dz
                            hook_dy = hdy
                            rehooked = True
                            break
                    if rehooked:
                        break
                    robot.move([cand_x, cand_y, lift_z], grasp_yaw)
                    curr_z = lift_z
            if rehooked:
                break
        if not rehooked:
            break

    ctx['cur_x'] = curr_x
    ctx['cur_y'] = curr_y
    ctx['cur_z'] = curr_z
    ctx['hook_dy'] = hook_dy
    ctx['lift_z'] = lift_z
    ctx['down_z'] = curr_z