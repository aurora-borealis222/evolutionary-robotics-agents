def perceive(robot, ctx):
    pts = robot.color_points('red')
    pts = np.asarray(pts, dtype=float)
    if pts.ndim == 2 and pts.shape[1] >= 3:
        pts = pts[:, :3]
        valid = np.all(np.isfinite(pts), axis=1)
        pts = pts[valid]
    else:
        pts = np.zeros((0, 3), dtype=float)

    if len(pts) < 5:
        res_red = robot.find_color('red')
        if res_red is not None:
            rxyz = np.array(res_red[0], dtype=float)
            ctx['tool_xyz'] = np.array(
                [rxyz[0] - 0.12045, rxyz[1] - 0.01705, rxyz[2]],
                dtype=float,
            )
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
        tight = pts[(dist_xy2 < 0.24) & (dist_z2 < 0.12)]
        if len(tight) >= 10 and len(tight) >= int(0.75 * len(pts)):
            pts = tight

        z_min = float(np.min(pts[:, 2]))
        z_max = float(np.max(pts[:, 2]))
        if z_max - z_min < 0.008:
            z_top = float(np.median(pts[:, 2]))
        else:
            bin_w = 0.0025
            n_bins = max(4, int(math.ceil((z_max - z_min) / bin_w)))
            hist, edges = np.histogram(pts[:, 2], bins=n_bins, range=(z_min, z_max))
            max_cnt = int(np.max(hist))
            win_counts = np.zeros(n_bins, dtype=np.int32)
            for idx in range(n_bins):
                lo = max(0, idx - 1)
                hi = min(n_bins, idx + 2)
                win_counts[idx] = int(np.sum(hist[lo:hi]))
            max_win = int(np.max(win_counts))
            bin_thresh = max(2, int(0.10 * max_cnt))
            win_thresh = max(3, int(0.20 * max_win))
            z_top = float(np.percentile(pts[:, 2], 90))
            for idx in range(n_bins - 1, -1, -1):
                if hist[idx] >= bin_thresh and win_counts[idx] >= win_thresh:
                    z_cand = 0.5 * (edges[idx] + edges[idx + 1])
                    near = pts[np.abs(pts[:, 2] - z_cand) <= 0.008]
                    if len(near) >= 3:
                        z_top = float(np.median(near[:, 2]))
                        break

        tool_z = z_top - 0.025

        in_z = pts[(pts[:, 2] >= z_top - 0.042) & (pts[:, 2] <= z_top + 0.012)]
        if len(in_z) < 15:
            in_z = pts[(pts[:, 2] >= z_top - 0.065) & (pts[:, 2] <= z_top + 0.015)]
        fit_pts = in_z if len(in_z) >= 15 else pts

        px = fit_pts[:, 0]
        py = fit_pts[:, 1]
        res = 0.0025
        pad = 0.06
        gx0 = float(np.min(px)) - pad
        gx1 = float(np.max(px)) + pad
        gy0 = float(np.min(py)) - pad
        gy1 = float(np.max(py)) + pad
        if gx1 - gx0 > 0.60:
            gx0 = float(np.percentile(px, 1.0)) - pad
            gx1 = float(np.percentile(px, 99.0)) + pad
        if gy1 - gy0 > 0.50:
            gy0 = float(np.percentile(py, 1.0)) - pad
            gy1 = float(np.percentile(py, 99.0)) + pad

        nx = max(84, int(math.ceil((gx1 - gx0) / res)))
        ny = max(54, int(math.ceil((gy1 - gy0) / res)))

        ix = np.floor((px - gx0) / res).astype(np.int32)
        iy = np.floor((py - gy0) / res).astype(np.int32)
        keep = (ix >= 0) & (ix < nx) & (iy >= 0) & (iy < ny)
        ix = ix[keep]
        iy = iy[keep]

        if len(ix) >= 5:
            cnt = np.zeros((nx, ny), dtype=np.int32)
            np.add.at(cnt, (ix, iy), 1)
            nz = cnt[cnt > 0]
            cap = max(1, int(np.percentile(nz, 50)))
            wts = np.minimum(cnt, cap).astype(np.int64)
            sat = np.zeros((nx + 1, ny + 1), dtype=np.int64)
            sat[1:, 1:] = np.cumsum(np.cumsum(wts, axis=0), axis=1)

            m = nx - 80 + 1
            n = ny - 50 + 1
            c1 = (
                sat[60:60 + m, 20:20 + n]
                - sat[0:m, 20:20 + n]
                - sat[60:60 + m, 0:n]
                + sat[0:m, 0:n]
            )
            c2 = (
                sat[80:80 + m, 50:50 + n]
                - sat[60:60 + m, 50:50 + n]
                - sat[80:80 + m, 0:n]
                + sat[60:60 + m, 0:n]
            )
            score = c1 + c2
            best = int(score.max())
            bi, bj = np.where(score == best)
            tool_x = gx0 + float(np.mean(bi)) * res
            tool_y = gy0 + float(np.mean(bj)) * res + 0.025

            if len(fit_pts) > 2000:
                sub_idx = np.linspace(0, len(fit_pts) - 1, 2000, dtype=int)
                rx = fit_pts[sub_idx, 0]
                ry = fit_pts[sub_idx, 1]
            else:
                rx = px
                ry = py

            clamp_d = 0.015
            for half_span, step in ((0.010, 0.002), (0.003, 0.0005)):
                n_s = int(round((2.0 * half_span) / step)) + 1
                dx_vals = np.linspace(-half_span, half_span, n_s)
                dy_vals = np.linspace(-half_span, half_span, n_s)
                min_loss = float('inf')
                losses = np.zeros((n_s, n_s), dtype=float)
                for ii in range(n_s):
                    txc = tool_x + float(dx_vals[ii])
                    dx1 = np.maximum(0.0, np.maximum(txc - rx, rx - (txc + 0.15)))
                    dx2 = np.maximum(0.0, np.maximum((txc + 0.15) - rx, rx - (txc + 0.20)))
                    dx1_sq = dx1 * dx1
                    dx2_sq = dx2 * dx2
                    for jj in range(n_s):
                        tyc = tool_y + float(dy_vals[jj])
                        y0 = tyc - 0.025
                        dy1 = np.maximum(0.0, np.maximum(y0 - ry, ry - (tyc + 0.025)))
                        dy2 = np.maximum(0.0, np.maximum(y0 - ry, ry - (tyc + 0.10)))
                        d_sq = np.minimum(dx1_sq + dy1 * dy1, dx2_sq + dy2 * dy2)
                        loss_val = float(np.mean(np.minimum(np.sqrt(d_sq), clamp_d)))
                        losses[ii, jj] = loss_val
                        if loss_val < min_loss:
                            min_loss = loss_val
                oi, oj = np.where(losses <= min_loss + 1e-9)
                tool_x = tool_x + float(np.mean(dx_vals[oi]))
                tool_y = tool_y + float(np.mean(dy_vals[oj]))
        else:
            x_min = float(np.percentile(px, 0.5))
            x_max = float(np.percentile(px, 99.5))
            tool_x = 0.5 * (x_min + (x_max - 0.2))
            y_min = float(np.percentile(py, 0.5))
            y_max = float(np.percentile(py, 99.5))
            tool_y = 0.5 * ((y_min + 0.025) + (y_max - 0.1))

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
    chosen_gz = tz
    lift_z = tz + 0.10

    robot.open()
    grasped = False
    for dx in (0.03, 0.025, 0.04, 0.05, 0.06):
        cand_x = tx + dx
        for lz in (lift_z, tz + 0.08):
            if robot.move([cand_x, grasp_y, lz], 0.0):
                for gz in (grasp_z, grasp_z + 0.005, grasp_z + 0.010):
                    if robot.move([cand_x, grasp_y, gz], 0.0):
                        grasp_dx = dx
                        lift_z = lz
                        chosen_gz = gz
                        grasped = True
                        break
                if grasped:
                    break
                robot.move([cand_x, grasp_y, lz], 0.0)
        if grasped:
            break
    robot.close()
    if not robot.move([tx + grasp_dx, grasp_y, lift_z], 0.0):
        for lz in (tz + 0.08, tz + 0.065):
            if robot.move([tx + grasp_dx, grasp_y, lz], 0.0):
                lift_z = lz
                break

    ctx['grasp_dx'] = grasp_dx
    ctx['grasp_x'] = tx + grasp_dx
    ctx['grasp_y'] = grasp_y
    ctx['grasp_z'] = chosen_gz
    ctx['lift_z'] = lift_z
    ctx['hook_dx_inner'] = 0.15 - grasp_dx
    ctx['hook_dx_outer'] = 0.20 - grasp_dx
    ctx['hook_dy'] = 0.058
    ctx['down_z'] = chosen_gz + 0.008


def hook(robot, ctx):
    cube_xyz = ctx['cube_xyz']
    cx, cy = float(cube_xyz[0]), float(cube_xyz[1])

    hook_dx_inner = ctx['hook_dx_inner']
    lift_z = ctx['lift_z']
    down_z = ctx['down_z']
    tz = float(ctx['tool_xyz'][2])
    gz = float(ctx.get('grasp_z', tz))
    grasp_x = float(ctx['grasp_x'])
    grasp_y = float(ctx['grasp_y'])

    hook_x = None
    hook_y = cy - ctx['hook_dy']
    chosen_lift_z = lift_z
    chosen_down_z = down_z
    chosen_dy = ctx['hook_dy']

    if cy >= 0.0:
        dy_list = (ctx['hook_dy'], 0.068, 0.075, 0.048)
    else:
        dy_list = (ctx['hook_dy'], 0.048, 0.045, 0.068)

    for dy_cand in dy_list:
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
                for dz in (down_z, gz + 0.014, gz + 0.020):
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
    base_x = -0.615
    base_y = 0.0
    hook_dx_inner = ctx['hook_dx_inner']
    curr_x = float(ctx['hook_x'])
    curr_y = float(ctx['hook_y'])
    down_z = float(ctx['down_z'])
    lift_z = float(ctx['lift_z'])
    hook_dy = float(ctx['hook_dy'])
    tz = float(ctx['tool_xyz'][2])
    gz = float(ctx.get('grasp_z', tz))

    desired_dist = 0.48
    max_attempts = 3

    for attempt in range(max_attempts):
        curr_z = down_z
        start_x = curr_x
        start_y = curr_y
        cube_y = curr_y + hook_dy

        # First close the margin straight in -x so the hook inner face catches the cube cleanly
        engage_dist = 0.035
        engage_x = curr_x - engage_dist
        cube_x_est = curr_x + hook_dx_inner - 0.02
        if math.hypot(cube_x_est - base_x, cube_y - base_y) > 0.50:
            if robot.move([engage_x, curr_y, curr_z], 0.0):
                curr_x = engage_x
            else:
                half_ex = 0.5 * (curr_x + engage_x)
                if robot.move([half_ex, curr_y, curr_z], 0.0):
                    curr_x = half_ex
                    if robot.move([engage_x, curr_y, curr_z], 0.0):
                        curr_x = engage_x
                elif robot.move([engage_x, curr_y, min(curr_z + 0.006, gz + 0.018)], 0.0):
                    curr_x = engage_x
                    curr_z = min(curr_z + 0.006, gz + 0.018)

        # If the cube is on the -y side, moving in +y pushes it into the inner L-corner toward y=0
        if cube_y < -0.04:
            want_dy = min(abs(cube_y) - 0.02, 0.16)
            target_cy = cube_y + want_dy
        else:
            target_cy = cube_y

        dy_base = abs(target_cy - base_y)
        if dy_base < desired_dist:
            target_cx = base_x + math.sqrt(desired_dist * desired_dist - dy_base * dy_base)
        else:
            target_cx = base_x + 0.265
        target_cx = max(target_cx, -0.35)
        target_x = target_cx + 0.02 - hook_dx_inner
        if target_x > curr_x:
            target_x = curr_x
        target_y = target_cy - hook_dy
        if target_y < curr_y:
            target_y = curr_y

        dist_x = curr_x - target_x
        dist_y = target_y - curr_y
        total_dist = math.hypot(dist_x, dist_y)
        if total_dist > 1e-4:
            steps = max(1, int(math.ceil(total_dist / 0.035)))
            step_start_x = curr_x
            step_start_y = curr_y
            for i in range(1, steps + 1):
                est_cx = curr_x + hook_dx_inner - 0.02
                est_cy = curr_y + hook_dy
                if math.hypot(est_cx - base_x, est_cy - base_y) < 0.50:
                    break
                frac = i / float(steps)
                nx_pos = step_start_x + (target_x - step_start_x) * frac
                ny_pos = step_start_y + (target_y - step_start_y) * frac

                if robot.move([nx_pos, ny_pos, curr_z], 0.0):
                    curr_x = nx_pos
                    curr_y = ny_pos
                elif ny_pos != curr_y and robot.move([nx_pos, curr_y, curr_z], 0.0):
                    curr_x = nx_pos
                    step_start_y = curr_y
                    target_y = curr_y
                else:
                    half_x = 0.5 * (curr_x + nx_pos)
                    half_y = 0.5 * (curr_y + ny_pos)
                    moved = False
                    if robot.move([half_x, half_y, curr_z], 0.0):
                        curr_x = half_x
                        curr_y = half_y
                        moved = True
                        if robot.move([nx_pos, ny_pos, curr_z], 0.0):
                            curr_x = nx_pos
                            curr_y = ny_pos
                            continue
                    if not moved:
                        alt_z = min(curr_z + 0.006, gz + 0.018)
                        if alt_z > curr_z + 0.001 and robot.move([nx_pos, ny_pos, alt_z], 0.0):
                            curr_x = nx_pos
                            curr_y = ny_pos
                            curr_z = alt_z
                            continue
                    break

        lifted = False
        for lz in (lift_z, max(lift_z - 0.015, curr_z + 0.04), curr_z + 0.04):
            if robot.move([curr_x, curr_y, lz], 0.0):
                lift_z = lz
                lifted = True
                break

        clear_x = curr_x
        clear_y = curr_y
        if lifted:
            if curr_y >= 0.0:
                clear_y_list = (curr_y - 0.09, curr_y - 0.06, curr_y + 0.08)
            else:
                clear_y_list = (curr_y + 0.09, curr_y + 0.06, curr_y - 0.08)
            cleared = False
            for cy_cand in clear_y_list:
                if robot.move([curr_x, cy_cand, lift_z], 0.0):
                    clear_y = cy_cand
                    cleared = True
                    break
            if not cleared:
                for cx_cand in (curr_x + 0.05, curr_x + 0.03):
                    if robot.move([cx_cand, curr_y, lift_z], 0.0):
                        clear_x = cx_cand
                        break

        res_blue = robot.find_color('blue')
        if res_blue is None:
            break
        new_cube_xyz = res_blue[0]
        ncx, ncy = float(new_cube_xyz[0]), float(new_cube_xyz[1])
        dist_from_base = math.hypot(ncx - base_x, ncy - base_y)
        if dist_from_base < 0.55 or attempt == max_attempts - 1:
            break

        if ncy >= 0.0:
            dy_list = (hook_dy, 0.068, 0.075, 0.048)
        else:
            dy_list = (hook_dy, 0.048, 0.045, 0.068)

        rehooked = False
        for dy_cand in dy_list:
            hy = ncy - dy_cand
            for margin in (0.025, 0.015, 0.008):
                cand_x = ncx + 0.02 + margin - hook_dx_inner
                for lz in (lift_z, tz + 0.08, tz + 0.065):
                    ok_lift = robot.move([cand_x, hy, lz], 0.0)
                    if not ok_lift:
                        mid_x = 0.5 * (clear_x + cand_x)
                        mid_y = 0.5 * (clear_y + hy)
                        if robot.move([mid_x, mid_y, lz], 0.0) and robot.move([cand_x, hy, lz], 0.0):
                            ok_lift = True
                    if ok_lift:
                        for dz in (down_z, gz + 0.014, gz + 0.020):
                            if robot.move([cand_x, hy, dz], 0.0):
                                curr_x = cand_x
                                curr_y = hy
                                hook_dy = dy_cand
                                lift_z = lz
                                down_z = dz
                                rehooked = True
                                break
                        if rehooked:
                            break
                        robot.move([cand_x, hy, lz], 0.0)
                        break
                if rehooked:
                    break
            if rehooked:
                break
        if not rehooked:
            if curr_x == start_x and curr_y == start_y:
                break
            break