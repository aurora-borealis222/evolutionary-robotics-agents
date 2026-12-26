def perceive(robot, ctx):
    pts = robot.color_points('red')
    pts = np.asarray(pts, dtype=float)
    z_top = float(np.percentile(pts[:, 2], 98))
    top = pts[pts[:, 2] >= z_top - 0.015]
    if len(top) < 10:
        top = pts

    x_min = float(np.percentile(top[:, 0], 0.5))
    x_max = float(np.percentile(top[:, 0], 99.5))
    tool_x = 0.5 * (x_min + (x_max - 0.2))

    handle = top[top[:, 0] < tool_x + 0.135]
    if len(handle) >= 10:
        hy_min = float(np.percentile(handle[:, 1], 1.0))
        hy_max = float(np.percentile(handle[:, 1], 99.0))
        if hy_max - hy_min > 0.02:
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

    grasp_dx = 0.03
    grasp_y = ty
    grasp_z = tz
    grasp_yaw = 0.0
    chosen_lift_z = tz + 0.10
    grasped = False

    def try_at(dx, yaw, hover_list):
        cand_x = tx + dx
        for hz in hover_list:
            if robot.move([cand_x, grasp_y, hz], yaw):
                for gz in (tz, tz + 0.006, tz + 0.012):
                    if robot.move([cand_x, grasp_y, gz], yaw):
                        return dx, gz, yaw, hz
                if hz > tz + 0.13 and robot.move([cand_x, grasp_y, tz + 0.10], yaw):
                    for gz in (tz, tz + 0.006, tz + 0.012):
                        if robot.move([cand_x, grasp_y, gz], yaw):
                            return dx, gz, yaw, tz + 0.10
                return None
        return None

    robot.open()

    for dx in (0.03, 0.04, 0.025, 0.05):
        res = try_at(dx, 0.0, (tz + 0.10, tz + 0.08))
        if res is not None:
            grasp_dx, grasp_z, grasp_yaw, chosen_lift_z = res
            grasped = True
            break

    if not grasped:
        for dx in (0.07, 0.09, 0.11, 0.06, 0.08, 0.10, 0.12, 0.03, 0.04, 0.05):
            res = try_at(dx, 0.0, (tz + 0.18, tz + 0.24, tz + 0.12))
            if res is not None:
                grasp_dx, grasp_z, grasp_yaw, chosen_lift_z = res
                grasped = True
                break

    if not grasped:
        wp_x = 0.5 * (-0.15 + tx + 0.06)
        wp_y = 0.5 * grasp_y
        wp_z = tz + 0.22
        if robot.move([wp_x, wp_y, wp_z], 0.0):
            for dx in (0.03, 0.05, 0.07, 0.09, 0.11):
                res = try_at(dx, 0.0, (tz + 0.18, tz + 0.12, tz + 0.08))
                if res is not None:
                    grasp_dx, grasp_z, grasp_yaw, chosen_lift_z = res
                    grasped = True
                    break

    if not grasped:
        for yaw in (math.pi, -math.pi):
            for dx in (0.03, 0.05, 0.07, 0.09, 0.11, 0.12):
                res = try_at(dx, yaw, (tz + 0.16, tz + 0.10, tz + 0.08))
                if res is not None:
                    grasp_dx, grasp_z, grasp_yaw, chosen_lift_z = res
                    grasped = True
                    break
            if grasped:
                break
            wp_x = 0.5 * (-0.15 + tx + 0.06)
            wp_y = 0.5 * grasp_y
            wp_z = tz + 0.22
            if robot.move([wp_x, wp_y, wp_z], yaw):
                for dx in (0.03, 0.05, 0.07, 0.09, 0.11):
                    res = try_at(dx, yaw, (tz + 0.16, tz + 0.10, tz + 0.08))
                    if res is not None:
                        grasp_dx, grasp_z, grasp_yaw, chosen_lift_z = res
                        grasped = True
                        break
            if grasped:
                break

    robot.close()
    cur_z = grasp_z
    lift_cands = []
    for lz in (grasp_z + 0.10, chosen_lift_z, grasp_z + 0.08, grasp_z + 0.065, grasp_z + 0.12, grasp_z + 0.05):
        if all(abs(lz - prev) > 1e-4 for prev in lift_cands):
            lift_cands.append(lz)
    for lz in lift_cands:
        if robot.move([tx + grasp_dx, grasp_y, lz], grasp_yaw):
            chosen_lift_z = lz
            cur_z = lz
            break

    ctx['grasp_dx'] = grasp_dx
    ctx['grasp_z'] = grasp_z
    ctx['grasp_yaw'] = grasp_yaw
    ctx['lift_z'] = chosen_lift_z
    ctx['hook_dx_inner'] = 0.15 - grasp_dx
    ctx['hook_dx_outer'] = 0.20 - grasp_dx
    ctx['hook_dy'] = 0.0625
    ctx['down_z'] = grasp_z + 0.006
    ctx['cur_x'] = tx + grasp_dx
    ctx['cur_y'] = grasp_y
    ctx['cur_z'] = cur_z


def hook(robot, ctx):
    cube_xyz = ctx['cube_xyz']
    cx, cy = float(cube_xyz[0]), float(cube_xyz[1])

    hook_dx_inner = ctx['hook_dx_inner']
    base_hook_dy = ctx['hook_dy']
    lift_z = ctx['lift_z']
    gz = float(ctx.get('grasp_z', ctx['tool_xyz'][2]))
    gyaw = float(ctx.get('grasp_yaw', 0.0))
    cur_x = float(ctx.get('cur_x', ctx['tool_xyz'][0] + ctx['grasp_dx']))
    cur_y = float(ctx.get('cur_y', ctx['tool_xyz'][1]))

    hook_x = None
    hook_y = cy - base_hook_dy
    chosen_dy = base_hook_dy
    chosen_lift_z = lift_z
    chosen_down_z = gz + 0.006

    lz_opts = (lift_z, gz + 0.08, gz + 0.065)
    dz_opts = (gz + 0.006, gz + 0.010, gz + 0.014)
    dy_opts = (base_hook_dy, 0.056, 0.068, 0.050)
    margins = (0.028, 0.022, 0.016, 0.010, 0.005)

    for hdy in dy_opts:
        cand_y = cy - hdy
        for margin in margins:
            cand_x = cx + 0.02 + margin - hook_dx_inner
            ok_lift = False
            for lz in lz_opts:
                if robot.move([cand_x, cand_y, lz], gyaw):
                    chosen_lift_z = lz
                    cur_x = cand_x
                    cur_y = cand_y
                    ok_lift = True
                    break
                mid_x = 0.5 * (cur_x + cand_x)
                mid_y = 0.5 * (cur_y + cand_y)
                if robot.move([mid_x, mid_y, lz], gyaw):
                    cur_x = mid_x
                    cur_y = mid_y
                    if robot.move([cand_x, cand_y, lz], gyaw):
                        chosen_lift_z = lz
                        cur_x = cand_x
                        cur_y = cand_y
                        ok_lift = True
                        break
            if ok_lift:
                ok_down = False
                for dz in dz_opts:
                    if robot.move([cand_x, cand_y, dz], gyaw):
                        hook_x = cand_x
                        hook_y = cand_y
                        chosen_dy = hdy
                        chosen_down_z = dz
                        ok_down = True
                        break
                if ok_down:
                    break
                robot.move([cand_x, cand_y, chosen_lift_z], gyaw)
        if hook_x is not None:
            break

    if hook_x is None:
        hook_x = cx + 0.02 + 0.016 - hook_dx_inner
        hook_y = cy - base_hook_dy
        robot.move([hook_x, hook_y, chosen_down_z], gyaw)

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
    curr_x = float(ctx['hook_x'])
    curr_y = float(ctx['hook_y'])
    curr_z = float(ctx['down_z'])
    lift_z = float(ctx['lift_z'])
    hook_dy = float(ctx['hook_dy'])
    gz = float(ctx.get('grasp_z', ctx['tool_xyz'][2]))
    gyaw = float(ctx.get('grasp_yaw', 0.0))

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
            if robot.move([nx, curr_y, curr_z], gyaw):
                curr_x = nx
                continue
            mx = 0.5 * (curr_x + nx)
            if robot.move([mx, curr_y, curr_z], gyaw):
                curr_x = mx
                continue
            moved_alt = False
            if curr_z < gz + 0.015:
                az = curr_z + 0.006
                if robot.move([nx, curr_y, az], gyaw):
                    curr_x = nx
                    curr_z = az
                    moved_alt = True
                elif robot.move([mx, curr_y, az], gyaw):
                    curr_x = mx
                    curr_z = az
                    moved_alt = True
            if moved_alt:
                continue
            sx = max(target_x, curr_x - 0.015)
            if sx < curr_x - 0.002 and robot.move([sx, curr_y, curr_z], gyaw):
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
                if robot.move([curr_x, ny, curr_z], gyaw):
                    curr_y = ny
                    continue
                my = 0.5 * (curr_y + ny)
                if robot.move([curr_x, my, curr_z], gyaw):
                    curr_y = my
                    continue
                break

        park_z = curr_z
        for lz in (lift_z, curr_z + 0.07, curr_z + 0.05):
            if robot.move([curr_x, curr_y, lz], gyaw):
                park_z = lz
                break

        cleared = False
        for lz in (park_z, park_z + 0.03):
            for dy_clr in (0.10, 0.07):
                if robot.move([curr_x, curr_y - dy_clr, lz], gyaw):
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
            dz_opts = (gz + 0.004, gz + 0.008, gz + 0.012)
        else:
            margins = (0.028, 0.022, 0.016, 0.010, 0.005)
            dz_opts = (gz + 0.006, gz + 0.010, gz + 0.014)

        rehooked = False
        for hdy in (0.0625, 0.056, 0.068, 0.050):
            cand_y = ncy - hdy
            for margin in margins:
                cand_x = ncx + 0.02 + margin - hook_dx_inner
                ok_lift = False
                for lz in (lift_z, gz + 0.08, gz + 0.065):
                    if robot.move([cand_x, cand_y, lz], gyaw):
                        curr_x = cand_x
                        curr_y = cand_y
                        curr_z = lz
                        lift_z = lz
                        ok_lift = True
                        break
                    mid_x = 0.5 * (curr_x + cand_x)
                    mid_y = 0.5 * (curr_y + cand_y)
                    if robot.move([mid_x, mid_y, lz], gyaw):
                        curr_x = mid_x
                        curr_y = mid_y
                        curr_z = lz
                        if robot.move([cand_x, cand_y, lz], gyaw):
                            curr_x = cand_x
                            curr_y = cand_y
                            curr_z = lz
                            lift_z = lz
                            ok_lift = True
                            break
                if ok_lift:
                    for dz in dz_opts:
                        if robot.move([cand_x, cand_y, dz], gyaw):
                            curr_x = cand_x
                            curr_y = cand_y
                            curr_z = dz
                            hook_dy = hdy
                            rehooked = True
                            break
                    if rehooked:
                        break
                    robot.move([cand_x, cand_y, lift_z], gyaw)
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