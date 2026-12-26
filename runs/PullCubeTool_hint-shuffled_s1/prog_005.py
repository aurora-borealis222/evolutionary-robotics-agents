def perceive(robot, ctx):
    pts = robot.color_points('red')
    pts = np.asarray(pts, dtype=float)
    z_top = float(np.percentile(pts[:, 2], 98))
    top = pts[pts[:, 2] >= z_top - 0.008]
    if len(top) < 20:
        top = pts[pts[:, 2] >= z_top - 0.015]
    if len(top) < 10:
        top = pts

    x_min = float(np.percentile(top[:, 0], 1.0))
    x_max = float(np.percentile(top[:, 0], 99.0))
    tool_x = 0.5 * (x_min + (x_max - 0.2))

    handle = top[top[:, 0] < tool_x + 0.135]
    if len(handle) >= 10:
        hy_min = float(np.percentile(handle[:, 1], 1.0))
        hy_max = float(np.percentile(handle[:, 1], 99.0))
        if hy_max - hy_min > 0.02:
            tool_y = 0.5 * (hy_min + hy_max)
        else:
            y_min = float(np.percentile(top[:, 1], 1.0))
            y_max = float(np.percentile(top[:, 1], 99.0))
            tool_y = 0.5 * ((y_min + 0.025) + (y_max - 0.1))
    else:
        y_min = float(np.percentile(top[:, 1], 1.0))
        y_max = float(np.percentile(top[:, 1], 99.0))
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
        bpts = robot.color_points('blue')
        if bpts is not None and len(bpts) > 0:
            bpts = np.asarray(bpts, dtype=float)
            ctx['cube_xyz'] = np.array(
                [float(np.median(bpts[:, 0])), float(np.median(bpts[:, 1])), float(np.percentile(bpts[:, 2], 95) - 0.02)],
                dtype=float,
            )
            ctx['cube_yaw'] = 0.0
        else:
            ctx['cube_xyz'] = None
            ctx['cube_yaw'] = 0.0


def grasp_tool(robot, ctx):
    tool_xyz = ctx['tool_xyz']
    tx, ty, tz = float(tool_xyz[0]), float(tool_xyz[1]), float(tool_xyz[2])

    grasp_dx = 0.025
    grasp_y = ty
    grasp_z = tz
    lift_opts = (tz + 0.075, tz + 0.065, tz + 0.090)
    chosen_lift_z = lift_opts[0]
    grasped = False

    robot.open()
    for dx in (0.022, 0.025, 0.030, 0.018, 0.035):
        cand_x = tx + dx
        ok_top = False
        for lz in lift_opts:
            if robot.move([cand_x, grasp_y, lz], 0.0):
                chosen_lift_z = lz
                ok_top = True
                break
        if ok_top:
            if robot.move([cand_x, grasp_y, grasp_z], 0.0):
                grasp_dx = dx
                grasped = True
                break
            mid_z = 0.5 * (chosen_lift_z + grasp_z)
            if robot.move([cand_x, grasp_y, mid_z], 0.0):
                if robot.move([cand_x, grasp_y, grasp_z], 0.0):
                    grasp_dx = dx
                    grasped = True
                    break
            robot.move([cand_x, grasp_y, chosen_lift_z], 0.0)

    if not grasped:
        robot.move([tx + grasp_dx, grasp_y, grasp_z], 0.0)

    robot.close()
    cur_z = grasp_z
    for lz in (chosen_lift_z, tz + 0.065, tz + 0.085, tz + 0.055):
        if robot.move([tx + grasp_dx, grasp_y, lz], 0.0):
            chosen_lift_z = lz
            cur_z = lz
            break
        mid_z = 0.5 * (grasp_z + lz)
        if robot.move([tx + grasp_dx, grasp_y, mid_z], 0.0):
            cur_z = mid_z
            if robot.move([tx + grasp_dx, grasp_y, lz], 0.0):
                chosen_lift_z = lz
                cur_z = lz
                break

    ctx['grasp_dx'] = grasp_dx
    ctx['lift_z'] = chosen_lift_z
    ctx['hook_dx_inner'] = 0.15 - grasp_dx
    ctx['hook_dx_outer'] = 0.20 - grasp_dx
    ctx['hook_dy'] = 0.0625
    ctx['down_z'] = tz + 0.006
    ctx['cur_x'] = tx + grasp_dx
    ctx['cur_y'] = grasp_y
    ctx['cur_z'] = cur_z


def hook(robot, ctx):
    def move_smart(tx, ty, tz_target, cur):
        cx0, cy0, cz0 = cur[0], cur[1], cur[2]
        if robot.move([tx, ty, tz_target], 0.0):
            return True, [tx, ty, tz_target]

        dist_xy = math.hypot(tx - cx0, ty - cy0)
        if abs(tz_target - cz0) > 0.008 and dist_xy > 0.005:
            if robot.move([cx0, cy0, tz_target], 0.0):
                cz0 = tz_target
                if robot.move([tx, ty, tz_target], 0.0):
                    return True, [tx, ty, tz_target]

        dist = math.hypot(math.hypot(tx - cx0, ty - cy0), tz_target - cz0)
        if dist > 0.06:
            n_steps = min(8, int(math.ceil(dist / 0.06)))
            sx, sy, sz = cx0, cy0, cz0
            reached = True
            for i in range(1, n_steps + 1):
                frac = i / float(n_steps)
                nx = cx0 + (tx - cx0) * frac
                ny = cy0 + (ty - cy0) * frac
                nz = cz0 + (tz_target - cz0) * frac
                if robot.move([nx, ny, nz], 0.0):
                    sx, sy, sz = nx, ny, nz
                else:
                    reached = False
                    break
            if reached:
                return True, [sx, sy, sz]
            cx0, cy0, cz0 = sx, sy, sz

        if abs(cz0 - tz_target) <= 0.010 and abs(tx - cx0) > 0.01 and abs(ty - cy0) > 0.01:
            if robot.move([cx0, ty, tz_target], 0.0):
                cy_tmp = ty
                if robot.move([tx, ty, tz_target], 0.0):
                    return True, [tx, ty, tz_target]
                cy0 = cy_tmp
            elif robot.move([tx, cy0, tz_target], 0.0):
                cx_tmp = tx
                if robot.move([tx, ty, tz_target], 0.0):
                    return True, [tx, ty, tz_target]
                cx0 = cx_tmp

        return False, [cx0, cy0, cz0]

    def move_down(tx, ty, dz, cur):
        cz0 = cur[2]
        if robot.move([tx, ty, dz], 0.0):
            return True, [tx, ty, dz]
        mid_z = 0.5 * (cz0 + dz)
        if abs(cz0 - dz) > 0.025 and robot.move([tx, ty, mid_z], 0.0):
            if robot.move([tx, ty, dz], 0.0):
                return True, [tx, ty, dz]
            return False, [tx, ty, mid_z]
        return False, [cur[0], cur[1], cur[2]]

    cube_xyz = ctx['cube_xyz']
    cx, cy = float(cube_xyz[0]), float(cube_xyz[1])

    hook_dx_inner = float(ctx['hook_dx_inner'])
    base_hook_dy = float(ctx['hook_dy'])
    lift_z = float(ctx['lift_z'])
    tz = float(ctx['tool_xyz'][2])
    cur = [
        float(ctx.get('cur_x', ctx['tool_xyz'][0] + ctx['grasp_dx'])),
        float(ctx.get('cur_y', ctx['tool_xyz'][1])),
        float(ctx.get('cur_z', lift_z)),
    ]

    if cy > 0.05:
        dy_opts = (base_hook_dy, 0.070, 0.075, 0.055, 0.050, 0.080)
    elif cy < -0.05:
        dy_opts = (base_hook_dy, 0.055, 0.050, 0.046, 0.070, 0.075)
    else:
        dy_opts = (base_hook_dy, 0.055, 0.070, 0.050, 0.075)

    lz_opts = (lift_z, tz + 0.062, tz + 0.052, tz + 0.085)
    unique_lz = []
    for z_val in lz_opts:
        if all(abs(z_val - ez) > 0.004 for ez in unique_lz):
            unique_lz.append(z_val)

    dz_opts = (tz + 0.006, tz + 0.010, tz + 0.015, tz + 0.020)
    margins = (0.028, 0.020, 0.014, 0.008, 0.004)

    # First travel to a safe high staging pose near the cube so fine candidates are short moves.
    stage_x = cx - hook_dx_inner
    stage_y = cy - base_hook_dy
    stage_z = unique_lz[0]
    if math.hypot(stage_x - cur[0], stage_y - cur[1]) > 0.08:
        ok_stage, cur = move_smart(stage_x, stage_y, stage_z, cur)
        if not ok_stage and len(unique_lz) > 1:
            ok_stage, cur = move_smart(stage_x, stage_y, unique_lz[1], cur)

    hook_x = None
    hook_y = cy - base_hook_dy
    chosen_dy = base_hook_dy
    chosen_lift_z = cur[2]
    chosen_down_z = tz + 0.006

    # Order passes: generous clearance first, then closer margins/heights for hard reach poses.
    pass_configs = (
        (dy_opts[:3], margins[:3], unique_lz[:2]),
        (dy_opts, margins, unique_lz),
    )

    for p_dy, p_margins, p_lz in pass_configs:
        for hdy in p_dy:
            cand_y = cy - hdy
            for margin in p_margins:
                cand_x = cx + 0.02 + margin - hook_dx_inner
                ok_lift = False
                for lz in p_lz:
                    ok_move, cur = move_smart(cand_x, cand_y, lz, cur)
                    if ok_move:
                        chosen_lift_z = lz
                        ok_lift = True
                        break
                if ok_lift:
                    ok_down = False
                    for dz in dz_opts:
                        ok_d, cur = move_down(cand_x, cand_y, dz, cur)
                        if ok_d:
                            hook_x = cand_x
                            hook_y = cand_y
                            chosen_dy = hdy
                            chosen_down_z = dz
                            ok_down = True
                            break
                    if ok_down:
                        break
                    if abs(cur[2] - chosen_lift_z) > 0.004:
                        ok_up, cur = move_smart(cand_x, cand_y, chosen_lift_z, cur)
                        if not ok_up:
                            robot.move([cand_x, cand_y, chosen_lift_z], 0.0)
                            cur = [cand_x, cand_y, chosen_lift_z]
            if hook_x is not None:
                break
        if hook_x is not None:
            break

    if hook_x is None:
        hook_x = cur[0]
        hook_y = cur[1]
        chosen_down_z = cur[2]

    ctx['hook_x'] = hook_x
    ctx['hook_y'] = hook_y
    ctx['hook_dy'] = chosen_dy
    ctx['down_z'] = chosen_down_z
    ctx['lift_z'] = chosen_lift_z
    ctx['cur_x'] = cur[0]
    ctx['cur_y'] = cur[1]
    ctx['cur_z'] = cur[2]


def pull(robot, ctx):
    def move_smart(tx, ty, tz_target, cur):
        cx0, cy0, cz0 = cur[0], cur[1], cur[2]
        if robot.move([tx, ty, tz_target], 0.0):
            return True, [tx, ty, tz_target]

        dist_xy = math.hypot(tx - cx0, ty - cy0)
        if abs(tz_target - cz0) > 0.008 and dist_xy > 0.005:
            if robot.move([cx0, cy0, tz_target], 0.0):
                cz0 = tz_target
                if robot.move([tx, ty, tz_target], 0.0):
                    return True, [tx, ty, tz_target]

        dist = math.hypot(math.hypot(tx - cx0, ty - cy0), tz_target - cz0)
        if dist > 0.06:
            n_steps = min(8, int(math.ceil(dist / 0.06)))
            sx, sy, sz = cx0, cy0, cz0
            reached = True
            for i in range(1, n_steps + 1):
                frac = i / float(n_steps)
                nx = cx0 + (tx - cx0) * frac
                ny = cy0 + (ty - cy0) * frac
                nz = cz0 + (tz_target - cz0) * frac
                if robot.move([nx, ny, nz], 0.0):
                    sx, sy, sz = nx, ny, nz
                else:
                    reached = False
                    break
            if reached:
                return True, [sx, sy, sz]
            cx0, cy0, cz0 = sx, sy, sz

        if abs(cz0 - tz_target) <= 0.010 and abs(tx - cx0) > 0.01 and abs(ty - cy0) > 0.01:
            if robot.move([cx0, ty, tz_target], 0.0):
                cy_tmp = ty
                if robot.move([tx, ty, tz_target], 0.0):
                    return True, [tx, ty, tz_target]
                cy0 = cy_tmp
            elif robot.move([tx, cy0, tz_target], 0.0):
                cx_tmp = tx
                if robot.move([tx, ty, tz_target], 0.0):
                    return True, [tx, ty, tz_target]
                cx0 = cx_tmp

        return False, [cx0, cy0, cz0]

    base_x = -0.615
    base_y = 0.0
    hook_dx_inner = float(ctx['hook_dx_inner'])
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
            if robot.move([nx, curr_y, curr_z], 0.0):
                curr_x = nx
                continue
            mx = 0.5 * (curr_x + nx)
            if robot.move([mx, curr_y, curr_z], 0.0):
                curr_x = mx
                continue
            moved_alt = False
            if curr_z < tz + 0.020:
                az = curr_z + 0.006
                if robot.move([nx, curr_y, az], 0.0):
                    curr_x = nx
                    curr_z = az
                    moved_alt = True
                elif robot.move([mx, curr_y, az], 0.0):
                    curr_x = mx
                    curr_z = az
                    moved_alt = True
            if moved_alt:
                continue
            sx = max(target_x, curr_x - 0.015)
            if sx < curr_x - 0.002 and robot.move([sx, curr_y, curr_z], 0.0):
                curr_x = sx
                continue
            break

        est_cx = curr_x + hook_dx_inner - 0.02
        est_cy = curr_y + hook_dy
        est_dist = math.hypot(est_cx - base_x, est_cy - base_y)
        if est_dist >= 0.53 and est_cy < -0.05:
            gap = max(0.0, hook_dy - 0.045)
            needed_dy = min(-est_cy, 0.25)
            target_y = curr_y + gap + needed_dy
            while target_y - curr_y > 0.004:
                ny = min(target_y, curr_y + 0.03)
                if robot.move([curr_x, ny, curr_z], 0.0):
                    curr_y = ny
                    continue
                my = 0.5 * (curr_y + ny)
                if robot.move([curr_x, my, curr_z], 0.0):
                    curr_y = my
                    continue
                break

        park_z = curr_z
        for lz in (lift_z, tz + 0.075, tz + 0.062, curr_z + 0.05):
            if robot.move([curr_x, curr_y, lz], 0.0):
                park_z = lz
                break

        cleared = False
        for lz in (park_z, park_z + 0.025):
            for dy_clr in (0.10, 0.07):
                if robot.move([curr_x, curr_y - dy_clr, lz], 0.0):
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
            dz_opts = (tz + 0.004, tz + 0.008, tz + 0.012, tz + 0.018)
        else:
            margins = (0.028, 0.020, 0.014, 0.008, 0.004)
            dz_opts = (tz + 0.006, tz + 0.010, tz + 0.015, tz + 0.020)

        if ncy > 0.05:
            re_dy_opts = (0.0625, 0.070, 0.075, 0.055, 0.050)
        elif ncy < -0.05:
            re_dy_opts = (0.0625, 0.055, 0.050, 0.046, 0.070)
        else:
            re_dy_opts = (0.0625, 0.055, 0.070, 0.050)

        re_lz_opts = (lift_z, tz + 0.062, tz + 0.052, tz + 0.085)
        cur = [curr_x, curr_y, curr_z]
        rehooked = False
        for hdy in re_dy_opts:
            cand_y = ncy - hdy
            for margin in margins:
                cand_x = ncx + 0.02 + margin - hook_dx_inner
                ok_lift = False
                for lz in re_lz_opts:
                    ok_m, cur = move_smart(cand_x, cand_y, lz, cur)
                    if ok_m:
                        lift_z = lz
                        ok_lift = True
                        break
                if ok_lift:
                    for dz in dz_opts:
                        if robot.move([cand_x, cand_y, dz], 0.0):
                            cur = [cand_x, cand_y, dz]
                            hook_dy = hdy
                            rehooked = True
                            break
                        mid_z = 0.5 * (lift_z + dz)
                        if robot.move([cand_x, cand_y, mid_z], 0.0):
                            cur = [cand_x, cand_y, mid_z]
                            if robot.move([cand_x, cand_y, dz], 0.0):
                                cur = [cand_x, cand_y, dz]
                                hook_dy = hdy
                                rehooked = True
                                break
                    if rehooked:
                        break
                    robot.move([cand_x, cand_y, lift_z], 0.0)
                    cur = [cand_x, cand_y, lift_z]
            if rehooked:
                break
        curr_x, curr_y, curr_z = cur[0], cur[1], cur[2]
        if not rehooked:
            break

    ctx['cur_x'] = curr_x
    ctx['cur_y'] = curr_y
    ctx['cur_z'] = curr_z
    ctx['hook_dy'] = hook_dy
    ctx['lift_z'] = lift_z
    ctx['down_z'] = curr_z