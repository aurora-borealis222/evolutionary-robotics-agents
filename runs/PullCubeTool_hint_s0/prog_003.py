def perceive(robot, ctx):
    pts = robot.color_points('red')
    pts = np.asarray(pts, dtype=float)
    if pts.ndim != 2 or pts.shape[1] < 3 or len(pts) < 5:
        res_red = robot.find_color('red')
        if res_red is not None:
            ctx['tool_xyz'] = np.array(res_red[0], dtype=float)
            ctx['tool_yaw'] = 0.0
        else:
            ctx['tool_xyz'] = None
            ctx['tool_yaw'] = 0.0
    else:
        pts = pts[:, :3]
        valid = np.all(np.isfinite(pts), axis=1)
        pts = pts[valid]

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
            filtered2 = pts[(dist_xy2 < 0.23) & (dist_z2 < 0.10)]
            if len(filtered2) >= 20:
                pts = filtered2

            z_min = float(np.min(pts[:, 2]))
            z_max = float(np.max(pts[:, 2]))
            if z_max - z_min < 0.006:
                z_top = float(np.median(pts[:, 2]))
            else:
                bin_w = 0.0025
                n_bins = max(3, int(math.ceil((z_max - z_min) / bin_w)))
                hist, edges = np.histogram(pts[:, 2], bins=n_bins, range=(z_min, z_max))
                min_count = max(3, int(0.03 * len(pts)))
                z_top = float(np.percentile(pts[:, 2], 95))
                for idx in range(n_bins - 1, -1, -1):
                    lo = max(0, idx - 1)
                    hi = min(n_bins, idx + 2)
                    win_count = int(np.sum(hist[lo:hi]))
                    if win_count >= min_count and hist[idx] > 0:
                        z_cand = 0.5 * (edges[idx] + edges[idx + 1])
                        near = pts[np.abs(pts[:, 2] - z_cand) <= 0.006]
                        if len(near) >= 3:
                            z_top = float(np.median(near[:, 2]))
                            break

            tool_z = z_top - 0.025

            in_z = pts[(pts[:, 2] >= z_top - 0.060) & (pts[:, 2] <= z_top + 0.012)]
            if len(in_z) < 10:
                in_z = pts
            strict_top = in_z[np.abs(in_z[:, 2] - z_top) <= 0.006]
            top_pts = in_z[np.abs(in_z[:, 2] - z_top) <= 0.010]
            if len(strict_top) >= 60:
                fit_pts = strict_top
            elif len(top_pts) >= 40:
                fit_pts = top_pts
            else:
                fit_pts = in_z

            if len(fit_pts) >= 40:
                cell = 0.01
                fx0 = float(np.min(fit_pts[:, 0]))
                fy0 = float(np.min(fit_pts[:, 1]))
                cx_i = np.floor((fit_pts[:, 0] - fx0) / cell).astype(np.int32)
                cy_i = np.floor((fit_pts[:, 1] - fy0) / cell).astype(np.int32)
                cw = int(np.max(cx_i)) + 3
                ch = int(np.max(cy_i)) + 3
                if cw <= 80 and ch <= 80:
                    cgrid = np.zeros((cw, ch), dtype=np.int32)
                    np.add.at(cgrid, (cx_i + 1, cy_i + 1), 1)
                    nb = (
                        cgrid[0:cw - 2, 0:ch - 2] + cgrid[1:cw - 1, 0:ch - 2] + cgrid[2:cw, 0:ch - 2]
                        + cgrid[0:cw - 2, 1:ch - 1] + cgrid[1:cw - 1, 1:ch - 1] + cgrid[2:cw, 1:ch - 1]
                        + cgrid[0:cw - 2, 2:ch] + cgrid[1:cw - 1, 2:ch] + cgrid[2:cw, 2:ch]
                    )
                    keep_d = nb[cx_i, cy_i] >= 2
                    if int(np.sum(keep_d)) >= max(20, int(0.8 * len(fit_pts))):
                        fit_pts = fit_pts[keep_d]

            px = fit_pts[:, 0]
            py = fit_pts[:, 1]
            res = 0.00125
            pad = 0.04
            gx0 = float(np.percentile(px, 1.0)) - pad
            gx1 = float(np.percentile(px, 99.0)) + pad
            gy0 = float(np.percentile(py, 1.0)) - pad
            gy1 = float(np.percentile(py, 99.0)) + pad

            nx = max(165, int(math.ceil((gx1 - gx0) / res)))
            ny = max(105, int(math.ceil((gy1 - gy0) / res)))

            ix = np.floor((px - gx0) / res).astype(np.int32)
            iy = np.floor((py - gy0) / res).astype(np.int32)
            keep = (ix >= 0) & (ix < nx) & (iy >= 0) & (iy < ny)
            ix = ix[keep]
            iy = iy[keep]

            if len(ix) >= 5:
                cnt = np.zeros((nx, ny), dtype=np.int32)
                np.add.at(cnt, (ix, iy), 1)
                nz = cnt[cnt > 0]
                cap = max(2, int(np.percentile(nz, 90)))
                weights = np.minimum(cnt, cap).astype(np.int64)

                sat = np.zeros((nx + 1, ny + 1), dtype=np.int64)
                sat[1:, 1:] = np.cumsum(np.cumsum(weights, axis=0), axis=1)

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
                bi, bj = np.where(score == best)
                tool_x = gx0 + float(np.mean(bi)) * res
                tool_y = gy0 + float(np.mean(bj)) * res + 0.025

                ref_pts = strict_top if len(strict_top) >= 60 else fit_pts
                tx_cands = []
                ty_cands = []

                h_pts = ref_pts[
                    (ref_pts[:, 0] >= tool_x + 0.015)
                    & (ref_pts[:, 0] <= tool_x + 0.135)
                    & (ref_pts[:, 1] >= tool_y - 0.040)
                    & (ref_pts[:, 1] <= tool_y + 0.040)
                ]
                if len(h_pts) >= 20:
                    y_lo = float(np.percentile(h_pts[:, 1], 0.5))
                    y_hi = float(np.percentile(h_pts[:, 1], 99.5))
                    if 0.040 <= (y_hi - y_lo) <= 0.056:
                        ty_cand = 0.5 * (y_lo + y_hi)
                        if abs(ty_cand - tool_y) <= 0.012:
                            ty_cands.append(ty_cand)

                hy_pts = ref_pts[
                    (ref_pts[:, 0] >= tool_x + 0.158)
                    & (ref_pts[:, 0] <= tool_x + 0.208)
                    & (ref_pts[:, 1] >= tool_y - 0.040)
                    & (ref_pts[:, 1] <= tool_y + 0.115)
                ]
                if len(hy_pts) >= 20:
                    y_lo = float(np.percentile(hy_pts[:, 1], 0.5))
                    y_hi = float(np.percentile(hy_pts[:, 1], 99.5))
                    if 0.112 <= (y_hi - y_lo) <= 0.132:
                        ty_cand = 0.5 * (y_lo + y_hi) - 0.0375
                        if abs(ty_cand - tool_y) <= 0.012:
                            ty_cands.append(ty_cand)

                k_pts = ref_pts[
                    (ref_pts[:, 1] >= tool_y + 0.040)
                    & (ref_pts[:, 1] <= tool_y + 0.115)
                    & (ref_pts[:, 0] >= tool_x + 0.135)
                    & (ref_pts[:, 0] <= tool_x + 0.215)
                ]
                if len(k_pts) >= 20:
                    x_lo = float(np.percentile(k_pts[:, 0], 0.5))
                    x_hi = float(np.percentile(k_pts[:, 0], 99.5))
                    if 0.040 <= (x_hi - x_lo) <= 0.056:
                        tx_cand = 0.5 * (x_lo + x_hi) - 0.175
                        if abs(tx_cand - tool_x) <= 0.012:
                            tx_cands.append(tx_cand)

                b_pts = ref_pts[
                    (ref_pts[:, 1] >= tool_y - 0.040)
                    & (ref_pts[:, 1] <= tool_y + 0.020)
                    & (ref_pts[:, 0] >= tool_x - 0.015)
                    & (ref_pts[:, 0] <= tool_x + 0.215)
                ]
                if len(b_pts) >= 40:
                    x_lo = float(np.percentile(b_pts[:, 0], 0.5))
                    x_hi = float(np.percentile(b_pts[:, 0], 99.5))
                    if 0.185 <= (x_hi - x_lo) <= 0.208:
                        tx_cand = 0.5 * (x_lo + x_hi) - 0.100
                        if abs(tx_cand - tool_x) <= 0.012:
                            tx_cands.append(tx_cand)

                if len(tx_cands) > 0:
                    tool_x = float(np.mean(tx_cands))
                if len(ty_cands) > 0:
                    tool_y = float(np.mean(ty_cands))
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

    base_x = -0.615
    base_y = 0.0
    dx_order = (0.03, 0.04, 0.025, 0.05, 0.02, 0.06)
    cube_xyz = ctx.get('cube_xyz')
    if cube_xyz is not None:
        cx, cy = float(cube_xyz[0]), float(cube_xyz[1])
        est_hx = cx + 0.02 + 0.02 - (0.15 - 0.03)
        est_hy = cy - 0.058
        if math.hypot(est_hx - base_x, est_hy - base_y) > 0.72:
            dx_order = (0.025, 0.02, 0.03, 0.04, 0.05)

    grasp_dx = dx_order[0]
    grasp_y = ty
    grasp_z = tz
    lift_z = tz + 0.10

    robot.open()
    grasped = False
    for dx in dx_order:
        cand_x = tx + dx
        for lz in (tz + 0.10, tz + 0.08):
            if robot.move([cand_x, grasp_y, lz], 0.0):
                for gz in (grasp_z, grasp_z + 0.005):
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
    lifted = False
    for lz in (lift_z, tz + 0.08, tz + 0.065):
        if robot.move([tx + grasp_dx, grasp_y, lz], 0.0):
            lift_z = lz
            lifted = True
            break
    if not lifted:
        lift_z = tz + 0.065

    ctx['grasp_dx'] = grasp_dx
    ctx['grasp_x'] = tx + grasp_dx
    ctx['grasp_y'] = grasp_y
    ctx['lift_z'] = lift_z
    ctx['hook_dx_inner'] = 0.15 - grasp_dx
    ctx['hook_dx_outer'] = 0.20 - grasp_dx
    ctx['hook_dy'] = 0.058
    ctx['down_z'] = tz + 0.008


def hook(robot, ctx):
    cube_xyz = ctx['cube_xyz']
    cx, cy = float(cube_xyz[0]), float(cube_xyz[1])

    hook_dx_inner = ctx['hook_dx_inner']
    lift_z = ctx['lift_z']
    down_z = ctx['down_z']
    tz = float(ctx['tool_xyz'][2])
    grasp_x = float(ctx['grasp_x'])
    grasp_y = float(ctx['grasp_y'])

    if cy >= 0.0:
        dy_cands = (ctx['hook_dy'], 0.066, 0.072, 0.050)
    else:
        dy_cands = (ctx['hook_dy'], 0.050, 0.046, 0.066)

    hook_x = None
    hook_y = cy - ctx['hook_dy']
    chosen_lift_z = lift_z
    chosen_dy = ctx['hook_dy']

    for dy_cand in dy_cands:
        hy = cy - dy_cand
        for margin in (0.025, 0.018, 0.012, 0.006, 0.002):
            cand_x = cx + 0.02 + margin - hook_dx_inner
            ok_lift = False
            for lz in (lift_z, tz + 0.08, tz + 0.065, tz + 0.055):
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
                if robot.move([grasp_x, hy, lz], 0.0) and robot.move([cand_x, hy, lz], 0.0):
                    chosen_lift_z = lz
                    ok_lift = True
                    break
            if ok_lift:
                if robot.move([cand_x, hy, down_z], 0.0):
                    hook_x = cand_x
                    hook_y = hy
                    chosen_dy = dy_cand
                    break
                mid_z = 0.5 * (chosen_lift_z + down_z)
                if robot.move([cand_x, hy, mid_z], 0.0) and robot.move([cand_x, hy, down_z], 0.0):
                    hook_x = cand_x
                    hook_y = hy
                    chosen_dy = dy_cand
                    break
                robot.move([cand_x, hy, chosen_lift_z], 0.0)
        if hook_x is not None:
            break

    if hook_x is None:
        for dy_cand in dy_cands:
            hy = cy - dy_cand
            for margin in (0.018, 0.010, 0.004):
                cand_x = cx + 0.02 + margin - hook_dx_inner
                side_y = hy - 0.11
                if robot.move([cand_x, side_y, down_z], 0.0) and robot.move([cand_x, hy, down_z], 0.0):
                    hook_x = cand_x
                    hook_y = hy
                    chosen_dy = dy_cand
                    break
            if hook_x is not None:
                break

    if hook_x is None:
        hook_x = cx + 0.02 + 0.015 - hook_dx_inner
        robot.move([hook_x, hook_y, down_z], 0.0)

    ctx['hook_x'] = hook_x
    ctx['hook_y'] = hook_y
    ctx['hook_dy'] = chosen_dy
    ctx['lift_z'] = chosen_lift_z


def pull(robot, ctx):
    base_x = -0.615
    base_y = 0.0
    hook_dx_inner = ctx['hook_dx_inner']
    hook_x = ctx['hook_x']
    hook_y = ctx['hook_y']
    down_z = ctx['down_z']
    lift_z = ctx['lift_z']
    tz = float(ctx['tool_xyz'][2])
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
        for i in range(1, steps + 1):
            nx_pos = hook_x + (target_x - hook_x) * (i / float(steps))
            if robot.move([nx_pos, hook_y, down_z], 0.0):
                curr_x = nx_pos
            else:
                half_x = 0.5 * (curr_x + nx_pos)
                if robot.move([half_x, hook_y, down_z], 0.0):
                    curr_x = half_x
                    if robot.move([nx_pos, hook_y, down_z], 0.0):
                        curr_x = nx_pos
                else:
                    break

        lifted_z = lift_z
        for lz in (lift_z, tz + 0.08, tz + 0.065):
            if robot.move([curr_x, hook_y, lz], 0.0):
                lifted_z = lz
                break
        robot.move([curr_x, hook_y - 0.10, lifted_z], 0.0)

        res_blue = robot.find_color('blue')
        if res_blue is None:
            break
        new_cube_xyz = res_blue[0]
        ncx, ncy = float(new_cube_xyz[0]), float(new_cube_xyz[1])
        dist_from_base = math.hypot(ncx - base_x, ncy - base_y)
        if dist_from_base < 0.55 or attempt == 1:
            break

        rehooked = False
        dy_cands = (hook_dy, 0.066, 0.050) if ncy >= 0.0 else (hook_dy, 0.050, 0.066)
        for dy_cand in dy_cands:
            hy = ncy - dy_cand
            for margin in (0.025, 0.015, 0.008):
                cand_x = ncx + 0.02 + margin - hook_dx_inner
                if robot.move([cand_x, hy, lifted_z], 0.0) and robot.move([cand_x, hy, down_z], 0.0):
                    hook_x = cand_x
                    hook_y = hy
                    hook_dy = dy_cand
                    rehooked = True
                    break
            if rehooked:
                break
        if not rehooked:
            break