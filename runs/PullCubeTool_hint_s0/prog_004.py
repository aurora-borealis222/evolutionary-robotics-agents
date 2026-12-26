def perceive(robot, ctx):
    pts_raw = robot.color_points('red')
    pts = np.asarray(pts_raw, dtype=float)
    if pts.ndim == 2 and pts.shape[1] >= 3:
        pts = pts[:, :3]
        valid = np.all(np.isfinite(pts), axis=1)
        pts = pts[valid]
    else:
        pts = np.empty((0, 3), dtype=float)

    if len(pts) < 5:
        res_red = robot.find_color('red')
        if res_red is not None:
            ctx['tool_xyz'] = np.array(res_red[0], dtype=float)
        else:
            ctx['tool_xyz'] = None
        ctx['tool_yaw'] = 0.0
    else:
        med_z = float(np.median(pts[:, 2]))
        z_keep = pts[np.abs(pts[:, 2] - med_z) < 0.15]
        if len(z_keep) >= 10:
            pts = z_keep

        cx_min = float(np.min(pts[:, 0]))
        cx_max = float(np.max(pts[:, 0]))
        cy_min = float(np.min(pts[:, 1]))
        cy_max = float(np.max(pts[:, 1]))
        if (cx_max - cx_min > 0.35) or (cy_max - cy_min > 0.35):
            cb = 0.05
            nbx = max(1, int(math.ceil((cx_max - cx_min + 1e-6) / cb)))
            nby = max(1, int(math.ceil((cy_max - cy_min + 1e-6) / cb)))
            h2, ex, ey = np.histogram2d(
                pts[:, 0], pts[:, 1], bins=(nbx, nby),
                range=((cx_min, cx_min + nbx * cb), (cy_min, cy_min + nby * cb))
            )
            flat_idx = int(np.argmax(h2))
            hx, hy = flat_idx // nby, flat_idx % nby
            ref_x = 0.5 * (ex[hx] + ex[hx + 1])
            ref_y = 0.5 * (ey[hy] + ey[hy + 1])
            dist_ref = np.hypot(pts[:, 0] - ref_x, pts[:, 1] - ref_y)
            cluster = pts[dist_ref < 0.26]
            if len(cluster) >= 10:
                pts = cluster
        else:
            med_xy = np.median(pts[:, :2], axis=0)
            dist_xy = np.hypot(pts[:, 0] - med_xy[0], pts[:, 1] - med_xy[1])
            filtered = pts[dist_xy < 0.26]
            if len(filtered) >= 10:
                pts = filtered

        z_min = float(np.min(pts[:, 2]))
        z_max = float(np.max(pts[:, 2]))
        if z_max - z_min < 0.006:
            z_top = float(np.median(pts[:, 2]))
        else:
            bin_w = 0.002
            n_bins = max(3, int(math.ceil((z_max - z_min) / bin_w)))
            hist, edges = np.histogram(pts[:, 2], bins=n_bins, range=(z_min, z_max))
            min_count = max(5, int(0.05 * len(pts)))
            z_top = float(np.percentile(pts[:, 2], 92))
            for idx in range(n_bins - 1, -1, -1):
                if hist[idx] < max(2, int(0.015 * len(pts))):
                    continue
                lo = max(0, idx - 1)
                hi = min(n_bins, idx + 2)
                win_count = int(np.sum(hist[lo:hi]))
                if win_count >= min_count:
                    peak_rel = int(np.argmax(hist[lo:hi]))
                    p_idx = lo + peak_rel
                    z_cand = 0.5 * (edges[p_idx] + edges[p_idx + 1])
                    near = pts[np.abs(pts[:, 2] - z_cand) <= 0.006]
                    if len(near) >= 3:
                        z_top = float(np.median(near[:, 2]))
                        break

        tool_z = z_top - 0.025

        in_z = pts[(pts[:, 2] >= z_top - 0.038) & (pts[:, 2] <= z_top + 0.010)]
        if len(in_z) < 20:
            in_z = pts[(pts[:, 2] >= z_top - 0.055) & (pts[:, 2] <= z_top + 0.015)]
        if len(in_z) < 10:
            in_z = pts

        top_pts = in_z[np.abs(in_z[:, 2] - z_top) <= 0.008]
        fit_pts = in_z if len(in_z) >= 40 else (top_pts if len(top_pts) >= 10 else pts)

        px = fit_pts[:, 0]
        py = fit_pts[:, 1]
        res = 0.001
        pad = 0.05
        gx0 = float(np.percentile(px, 0.5)) - pad
        gx1 = float(np.percentile(px, 99.5)) + pad
        gy0 = float(np.percentile(py, 0.5)) - pad
        gy1 = float(np.percentile(py, 99.5)) + pad

        nx = max(205, int(math.ceil((gx1 - gx0) / res)))
        ny = max(130, int(math.ceil((gy1 - gy0) / res)))
        if nx > 700 or ny > 700:
            res = 0.0025
            nx = max(84, int(math.ceil((gx1 - gx0) / res)))
            ny = max(54, int(math.ceil((gy1 - gy0) / res)))
            h_len = 60
            t_len = 80
            h_wid = 20
            t_wid = 50
        else:
            h_len = 150
            t_len = 200
            h_wid = 50
            t_wid = 125

        ix = np.floor((px - gx0) / res).astype(np.int32)
        iy = np.floor((py - gy0) / res).astype(np.int32)
        keep = (ix >= 0) & (ix < nx) & (iy >= 0) & (iy < ny)
        ix = ix[keep]
        iy = iy[keep]

        if len(ix) >= 5:
            cnt = np.zeros((nx, ny), dtype=np.int32)
            np.add.at(cnt, (ix, iy), 1)
            sat = np.zeros((nx + 1, ny + 1), dtype=np.int32)
            sat[1:, 1:] = np.cumsum(np.cumsum(cnt, axis=0), axis=1)

            m = nx - t_len + 1
            n = ny - t_wid + 1
            c1 = (
                sat[h_len:h_len + m, h_wid:h_wid + n]
                - sat[0:m, h_wid:h_wid + n]
                - sat[h_len:h_len + m, 0:n]
                + sat[0:m, 0:n]
            )
            c2 = (
                sat[t_len:t_len + m, t_wid:t_wid + n]
                - sat[h_len:h_len + m, t_wid:t_wid + n]
                - sat[t_len:t_len + m, 0:n]
                + sat[h_len:h_len + m, 0:n]
            )
            score = c1 + c2
            best = int(score.max())
            bi, bj = np.where(score == best)
            tool_x = gx0 + float(np.mean(bi)) * res
            tool_y = gy0 + float(np.mean(bj)) * res + 0.025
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
    used_gz = tz
    lift_z = tz + 0.10

    robot.open()
    grasped = False
    for dx in (0.03, 0.04, 0.05, 0.02, 0.06):
        cand_x = tx + dx
        hover_ok = False
        chosen_hover = lift_z
        for lz in (tz + 0.10, tz + 0.08, tz + 0.065):
            if robot.move([cand_x, grasp_y, lz], 0.0):
                chosen_hover = lz
                hover_ok = True
                break
        if not hover_ok:
            continue
        for gz in (tz, tz + 0.005, tz + 0.010):
            if robot.move([cand_x, grasp_y, gz], 0.0):
                grasp_dx = dx
                used_gz = gz
                lift_z = chosen_hover
                grasped = True
                break
        if grasped:
            break
        robot.move([cand_x, grasp_y, chosen_hover], 0.0)

    robot.close()
    for lz in (tz + 0.10, tz + 0.08, tz + 0.065):
        if robot.move([tx + grasp_dx, grasp_y, lz], 0.0):
            lift_z = lz
            break

    ctx['grasp_dx'] = grasp_dx
    ctx['grasp_x'] = tx + grasp_dx
    ctx['grasp_y'] = grasp_y
    ctx['lift_z'] = lift_z
    ctx['hook_dx_inner'] = 0.15 - grasp_dx
    ctx['hook_dx_outer'] = 0.20 - grasp_dx
    ctx['hook_dy'] = 0.060
    ctx['down_z'] = used_gz + 0.008


def hook(robot, ctx):
    cube_xyz = ctx['cube_xyz']
    cx, cy = float(cube_xyz[0]), float(cube_xyz[1])

    hook_dx_inner = ctx['hook_dx_inner']
    lift_z = ctx['lift_z']
    down_z = ctx['down_z']
    tz = float(ctx['tool_xyz'][2])
    grasp_x = float(ctx['grasp_x'])
    grasp_y = float(ctx['grasp_y'])

    hook_x = None
    hook_y = cy - ctx['hook_dy']
    chosen_lift_z = lift_z
    chosen_dy = ctx['hook_dy']

    for dy_cand in (ctx['hook_dy'], 0.068, 0.050):
        hy = cy - dy_cand
        for margin in (0.025, 0.018, 0.012, 0.008):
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
            if ok_lift:
                if robot.move([cand_x, hy, down_z], 0.0):
                    hook_x = cand_x
                    hook_y = hy
                    chosen_dy = dy_cand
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


def pull(robot, ctx):
    base_x = -0.615
    base_y = 0.0
    hook_dx_inner = ctx['hook_dx_inner']
    hook_x = ctx['hook_x']
    hook_y = ctx['hook_y']
    down_z = ctx['down_z']
    lift_z = ctx['lift_z']
    hook_dy = ctx['hook_dy']
    tz = float(ctx['tool_xyz'][2])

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

        used_lz = lift_z
        for lz in (lift_z, tz + 0.08, tz + 0.065):
            if robot.move([curr_x, hook_y, lz], 0.0):
                used_lz = lz
                break
        if not robot.move([curr_x, hook_y - 0.10, used_lz], 0.0):
            robot.move([curr_x, hook_y - 0.08, used_lz], 0.0)

        res_blue = robot.find_color('blue')
        if res_blue is None:
            break
        new_cube_xyz = res_blue[0]
        ncx, ncy = float(new_cube_xyz[0]), float(new_cube_xyz[1])
        dist_from_base = math.hypot(ncx - base_x, ncy - base_y)
        if dist_from_base < 0.56 or attempt == 1:
            break

        rehooked = False
        hy = ncy - hook_dy
        for margin in (0.025, 0.015, 0.008):
            cand_x = ncx + 0.02 + margin - hook_dx_inner
            if robot.move([cand_x, hy, used_lz], 0.0) and robot.move([cand_x, hy, down_z], 0.0):
                hook_x = cand_x
                hook_y = hy
                lift_z = used_lz
                rehooked = True
                break
        if not rehooked:
            break