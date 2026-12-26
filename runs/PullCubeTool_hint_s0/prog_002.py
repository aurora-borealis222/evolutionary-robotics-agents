def perceive(robot, ctx):
    pts_raw = robot.color_points('red')
    pts = np.asarray(pts_raw, dtype=float) if pts_raw is not None else np.empty((0, 3), dtype=float)
    if pts.ndim == 2 and pts.shape[1] >= 3 and len(pts) > 0:
        pts = pts[:, :3]
        pts = pts[np.all(np.isfinite(pts), axis=1)]
    else:
        pts = np.empty((0, 3), dtype=float)

    if len(pts) < 5:
        res_red = robot.find_color('red')
        if res_red is not None:
            ctx['tool_xyz'] = np.array(res_red[0], dtype=float)
            ctx['tool_yaw'] = 0.0
        else:
            ctx['tool_xyz'] = None
            ctx['tool_yaw'] = 0.0
    else:
        med = np.median(pts, axis=0)
        dist_xy = np.hypot(pts[:, 0] - med[0], pts[:, 1] - med[1])
        dist_z = np.abs(pts[:, 2] - med[2])
        filtered = pts[(dist_xy < 0.30) & (dist_z < 0.15)]
        if len(filtered) >= 10:
            pts = filtered
            med2 = np.median(pts, axis=0)
            dist_xy2 = np.hypot(pts[:, 0] - med2[0], pts[:, 1] - med2[1])
            dist_z2 = np.abs(pts[:, 2] - med2[2])
            filtered2 = pts[(dist_xy2 < 0.25) & (dist_z2 < 0.10)]
            if len(filtered2) >= 10:
                pts = filtered2

        z = pts[:, 2]
        z_min = float(np.min(z))
        z_max = float(np.max(z))
        if z_max - z_min < 0.008:
            z_top = float(np.median(z))
        else:
            bin_w = 0.002
            n_bins = max(3, int(math.ceil((z_max - z_min) / bin_w)))
            hist, edges = np.histogram(z, bins=n_bins, range=(z_min, z_max))
            win = np.zeros(n_bins, dtype=np.int32)
            for idx in range(n_bins):
                lo = max(0, idx - 1)
                hi = min(n_bins, idx + 2)
                win[idx] = int(np.sum(hist[lo:hi]))
            max_win = int(np.max(win))
            min_count = max(3, int(0.04 * len(pts)), int(0.20 * max_win))
            z_top = float(np.percentile(z, 95))
            for idx in range(n_bins - 1, -1, -1):
                if win[idx] >= min_count and hist[idx] > 0:
                    z_cand = 0.5 * (edges[idx] + edges[idx + 1])
                    near = z[np.abs(z - z_cand) <= 0.006]
                    if len(near) >= 3:
                        z_top = float(np.median(near))
                        break

        tool_z = z_top - 0.025

        in_z = pts[(z >= z_top - 0.055) & (z <= z_top + 0.015)]
        if len(in_z) < 10:
            in_z = pts
        fit_pts = in_z

        px = fit_pts[:, 0]
        py = fit_pts[:, 1]
        res = 0.00125
        pad = 0.04
        gx0 = float(np.percentile(px, 1.0)) - pad
        gx1 = float(np.percentile(px, 99.0)) + pad
        gy0 = float(np.percentile(py, 1.0)) - pad
        gy1 = float(np.percentile(py, 99.0)) + pad

        mid_x = float(np.median(px))
        mid_y = float(np.median(py))
        gx0 = max(gx0, mid_x - 0.28)
        gx1 = min(gx1, mid_x + 0.28)
        gy0 = max(gy0, mid_y - 0.28)
        gy1 = min(gy1, mid_y + 0.28)

        nx = max(165, int(math.ceil((gx1 - gx0) / res)))
        ny = max(105, int(math.ceil((gy1 - gy0) / res)))

        ix = np.floor((px - gx0) / res).astype(np.int32)
        iy = np.floor((py - gy0) / res).astype(np.int32)
        keep = (ix >= 0) & (ix < nx) & (iy >= 0) & (iy < ny)
        ix = ix[keep]
        iy = iy[keep]

        if len(ix) >= 5:
            occ = np.zeros((nx, ny), dtype=np.int32)
            np.add.at(occ, (ix, iy), 1)
            sat = np.zeros((nx + 1, ny + 1), dtype=np.int32)
            sat[1:, 1:] = np.cumsum(np.cumsum(occ, axis=0), axis=1)

            m = nx - 160 + 1
            n = ny - 100 + 1
            c1 = (
                sat[120:120 + m, 40:40 + n]
                - sat[0:m, 40:40 + n]
                - sat[120:120 + m, 0:n]
                + sat[0:m, 0:n]
            )
            c2 = (
                sat[160:160 + m, 100:100 + n]
                - sat[120:120 + m, 100:100 + n]
                - sat[160:160 + m, 0:n]
                + sat[120:120 + m, 0:n]
            )
            score = c1 + c2
            best = int(score.max())
            if best > 0:
                bi, bj = np.where(score == best)
                tool_x = gx0 + 0.5 * (float(bi.min()) + float(bi.max())) * res
                tool_y = gy0 + 0.5 * (float(bj.min()) + float(bj.max())) * res + 0.025
                inlier_frac = float(best) / float(len(ix))
            else:
                x_min = float(np.percentile(px, 0.5))
                x_max = float(np.percentile(px, 99.5))
                tool_x = 0.5 * (x_min + (x_max - 0.2))
                y_min = float(np.percentile(py, 0.5))
                y_max = float(np.percentile(py, 99.5))
                tool_y = 0.5 * ((y_min + 0.025) + (y_max - 0.1))
                inlier_frac = 0.0
        else:
            x_min = float(np.percentile(px, 0.5))
            x_max = float(np.percentile(px, 99.5))
            tool_x = 0.5 * (x_min + (x_max - 0.2))
            y_min = float(np.percentile(py, 0.5))
            y_max = float(np.percentile(py, 99.5))
            tool_y = 0.5 * ((y_min + 0.025) + (y_max - 0.1))
            inlier_frac = 0.0

        if len(fit_pts) >= 15 and inlier_frac < 0.995:
            if len(fit_pts) > 600:
                idx_sub = np.linspace(0, len(fit_pts) - 1, 600).astype(np.int32)
                sx = px[idx_sub]
                sy = py[idx_sub]
            else:
                sx = px
                sy = py

            cur_x = tool_x
            cur_y = tool_y
            trunc_sq = 0.000225
            for rad, step in ((0.010, 0.002), (0.003, 0.0005)):
                xs = np.arange(cur_x - rad, cur_x + rad + 0.5 * step, step)
                ys = np.arange(cur_y - rad, cur_y + rad + 0.5 * step, step)
                min_cost = float('inf')
                best_xs = []
                best_ys = []
                for tx in xs:
                    dx1 = np.maximum(np.maximum(tx - sx, sx - (tx + 0.15)), 0.0)
                    dx2 = np.maximum(np.maximum((tx + 0.15) - sx, sx - (tx + 0.20)), 0.0)
                    dx1_sq = dx1 * dx1
                    dx2_sq = dx2 * dx2
                    for ty in ys:
                        dy1 = np.maximum(np.maximum((ty - 0.025) - sy, sy - (ty + 0.025)), 0.0)
                        dy2 = np.maximum(np.maximum((ty - 0.025) - sy, sy - (ty + 0.100)), 0.0)
                        d_sq = np.minimum(dx1_sq + dy1 * dy1, dx2_sq + dy2 * dy2)
                        cost = float(np.sum(np.minimum(d_sq, trunc_sq)))
                        if cost < min_cost - 1e-12:
                            min_cost = cost
                            best_xs = [float(tx)]
                            best_ys = [float(ty)]
                        elif cost <= min_cost + 1e-12:
                            best_xs.append(float(tx))
                            best_ys.append(float(ty))
                if best_xs:
                    cur_x = 0.5 * (min(best_xs) + max(best_xs))
                    cur_y = 0.5 * (min(best_ys) + max(best_ys))
            if math.hypot(cur_x - tool_x, cur_y - tool_y) <= 0.012:
                tool_x = cur_x
                tool_y = cur_y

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
    tool_xyz = ctx.get('tool_xyz')
    if tool_xyz is None:
        return
    tx, ty, tz = float(tool_xyz[0]), float(tool_xyz[1]), float(tool_xyz[2])

    grasp_dx = 0.03
    grasp_y = ty
    grasp_z = tz
    lift_z = tz + 0.10

    robot.open()
    grasped = False
    for dx in (0.03, 0.04, 0.05, 0.02, 0.06, 0.07, 0.08, 0.09, 0.10):
        cand_x = tx + dx
        for lz in (tz + 0.10, tz + 0.08, tz + 0.065):
            if robot.move([cand_x, grasp_y, lz], 0.0):
                for gz in (grasp_z, grasp_z + 0.005, grasp_z - 0.003):
                    if robot.move([cand_x, grasp_y, gz], 0.0):
                        grasp_dx = dx
                        lift_z = lz
                        grasped = True
                        break
                if grasped:
                    break
                robot.move([cand_x, grasp_y, lz], 0.0)
        if grasped:
            break

    robot.close()
    for lz in (lift_z, tz + 0.08, tz + 0.065):
        if robot.move([tx + grasp_dx, grasp_y, lz], 0.0):
            lift_z = lz
            break

    ctx['grasp_dx'] = grasp_dx
    ctx['grasp_x'] = tx + grasp_dx
    ctx['grasp_y'] = grasp_y
    ctx['lift_z'] = lift_z
    ctx['hook_dx_inner'] = 0.15 - grasp_dx
    ctx['hook_dx_outer'] = 0.20 - grasp_dx
    ctx['hook_dy'] = 0.0625
    ctx['down_z'] = tz + 0.008


def hook(robot, ctx):
    cube_xyz = ctx.get('cube_xyz')
    tool_xyz = ctx.get('tool_xyz')
    if cube_xyz is None or tool_xyz is None:
        return
    cx, cy = float(cube_xyz[0]), float(cube_xyz[1])

    hook_dx_inner = ctx['hook_dx_inner']
    lift_z = ctx['lift_z']
    down_z = ctx['down_z']
    tz = float(tool_xyz[2])
    grasp_x = float(ctx['grasp_x'])
    grasp_y = float(ctx['grasp_y'])

    hook_x = None
    hook_y = cy - ctx['hook_dy']
    chosen_lift_z = lift_z
    chosen_down_z = down_z
    chosen_dy = ctx['hook_dy']

    for dy_cand in (ctx['hook_dy'], 0.055, 0.070, 0.048):
        hy = cy - dy_cand
        for margin in (0.025, 0.018, 0.012, 0.006):
            cand_x = cx + 0.02 + margin - hook_dx_inner
            ok_lift = False
            for lz in (lift_z, tz + 0.08, tz + 0.065):
                if robot.move([cand_x, hy, lz], 0.0):
                    chosen_lift_z = lz
                    ok_lift = True
                    break
                mid_x = 0.5 * (grasp_x + cand_x)
                mid_y = 0.5 * (grasp_y + hy)
                if robot.move([mid_x, mid_y, lz], 0.0) and robot.move([cand_x, hy, lz], 0.0):
                    chosen_lift_z = lz
                    ok_lift = True
                    break
            if ok_lift:
                for dz in (down_z, down_z + 0.004):
                    if robot.move([cand_x, hy, dz], 0.0):
                        hook_x = cand_x
                        hook_y = hy
                        chosen_dy = dy_cand
                        chosen_down_z = dz
                        break
                if hook_x is not None:
                    break
                robot.move([cand_x, hy, chosen_lift_z], 0.0)
        if hook_x is not None:
            break

    if hook_x is None:
        hook_x = cx + 0.02 + 0.015 - hook_dx_inner
        robot.move([hook_x, hook_y, down_z], 0.0)

    ctx['hook_x'] = hook_x
    ctx['hook_y'] = hook_y
    ctx['hook_dy'] = chosen_dy
    ctx['lift_z'] = chosen_lift_z
    ctx['down_z'] = chosen_down_z


def pull(robot, ctx):
    if 'hook_x' not in ctx or 'hook_dx_inner' not in ctx:
        return
    base_x = -0.615
    base_y = 0.0
    hook_dx_inner = ctx['hook_dx_inner']
    hook_x = ctx['hook_x']
    hook_y = ctx['hook_y']
    down_z = ctx['down_z']
    lift_z = ctx['lift_z']
    hook_dy = ctx['hook_dy']

    for attempt in range(2):
        cube_y = hook_y + hook_dy
        desired_dist = 0.42
        dy_base = abs(cube_y - base_y)
        if dy_base < desired_dist:
            target_cx = base_x + math.sqrt(desired_dist * desired_dist - dy_base * dy_base)
        else:
            target_cx = base_x + 0.15
        target_cx = max(target_cx, -0.35)
        target_x = target_cx + 0.02 - hook_dx_inner
        if target_x > hook_x:
            target_x = hook_x

        dist_x = hook_x - target_x
        steps = max(1, int(math.ceil(dist_x / 0.04)))
        curr_x = hook_x
        fail_streak = 0
        for i in range(1, steps + 1):
            nx_pos = hook_x + (target_x - hook_x) * (i / float(steps))
            if robot.move([nx_pos, hook_y, down_z], 0.0):
                curr_x = nx_pos
                fail_streak = 0
            else:
                mid_x = 0.5 * (curr_x + nx_pos)
                if robot.move([mid_x, hook_y, down_z], 0.0):
                    curr_x = mid_x
                    fail_streak = 0
                else:
                    fail_streak += 1
                    if fail_streak >= 2:
                        break

        if not robot.move([curr_x, hook_y, lift_z], 0.0):
            robot.move([curr_x, hook_y, max(down_z + 0.04, lift_z - 0.015)], 0.0)
        robot.move([curr_x, hook_y - 0.10, lift_z], 0.0)

        res_blue = robot.find_color('blue')
        if res_blue is None:
            break
        new_cube_xyz = res_blue[0]
        ncx, ncy = float(new_cube_xyz[0]), float(new_cube_xyz[1])
        dist_from_base = math.hypot(ncx - base_x, ncy - base_y)
        if dist_from_base < 0.55 or attempt == 1:
            break

        rehooked = False
        hy = ncy - hook_dy
        for margin in (0.025, 0.015, 0.008):
            cand_x = ncx + 0.02 + margin - hook_dx_inner
            if robot.move([cand_x, hy, lift_z], 0.0) and robot.move([cand_x, hy, down_z], 0.0):
                hook_x = cand_x
                hook_y = hy
                rehooked = True
                break
        if not rehooked:
            break