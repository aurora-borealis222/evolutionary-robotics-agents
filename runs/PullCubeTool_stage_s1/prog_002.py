def perceive(robot, ctx):
    raw_pts = robot.color_points('red')
    if raw_pts is None:
        pts = np.zeros((0, 3), dtype=float)
    else:
        pts = np.asarray(raw_pts, dtype=float)
    if pts.ndim != 2 or pts.shape[1] != 3:
        pts = pts.reshape(-1, 3) if pts.size >= 3 else np.zeros((0, 3), dtype=float)
    pts = pts[np.all(np.isfinite(pts), axis=1)]
    if len(pts) >= 30:
        med_xy = np.median(pts[:, :2], axis=0)
        dists = np.hypot(pts[:, 0] - med_xy[0], pts[:, 1] - med_xy[1])
        inliers = pts[dists <= 0.28]
        if len(inliers) >= 20:
            pts = inliers
    if len(pts) > 0:
        z_vals = pts[:, 2]
        z_high = float(np.percentile(z_vals, 98))
        z_low = float(np.percentile(z_vals, 50))
        if z_high - z_low > 0.004:
            hist_lo = max(float(np.min(z_vals)), z_high - 0.03)
            hist_hi = max(hist_lo + 0.004, float(np.percentile(z_vals, 99.5)))
            bins = max(4, int(math.ceil((hist_hi - hist_lo) / 0.002)))
            counts, edges = np.histogram(z_vals, bins=bins, range=(hist_lo, hist_hi))
            peak_idx = int(np.argmax(counts))
            z_peak = 0.5 * (float(edges[peak_idx]) + float(edges[peak_idx + 1]))
            if z_peak < z_high - 0.015:
                band = z_vals[(z_vals >= z_high - 0.01) & (z_vals <= z_high + 0.006)]
                z_top = float(np.median(band)) if len(band) >= 5 else z_high
            else:
                band = z_vals[(z_vals >= z_peak - 0.006) & (z_vals <= z_peak + 0.006)]
                z_top = float(np.median(band)) if len(band) >= 5 else z_peak
        else:
            z_top = float(np.median(z_vals))
        top = pts[(z_vals >= z_top - 0.008) & (z_vals <= z_top + 0.008)]
        if len(top) < 20:
            top = pts[(z_vals >= z_top - 0.012) & (z_vals <= z_top + 0.01)]
        if len(top) < 15:
            top = pts
        med_top = np.median(top[:, :2], axis=0)
        d_top = np.hypot(top[:, 0] - med_top[0], top[:, 1] - med_top[1])
        top_clean = top[d_top <= 0.28]
        if len(top_clean) >= 15:
            top = top_clean
        tool_z = z_top - 0.025
        xs = top[:, 0]
        ys = top[:, 1]
        x_lo = float(np.min(xs))
        x_hi = float(np.max(xs))
        y_lo = float(np.min(ys))
        y_hi = float(np.max(ys))
        pad_x = max(0.04, 0.5 * (0.2 - (x_hi - x_lo)) + 0.03)
        pad_y = max(0.04, 0.5 * (0.125 - (y_hi - y_lo)) + 0.03)
        x0 = x_lo - pad_x
        y0 = y_lo - pad_y
        x1 = x_hi + pad_x
        y1 = y_hi + pad_y
        fitted = False
        tool_x = x_lo
        tool_y = y_lo + 0.025
        for res, wx_hook0, wx_all, wy_handle, wy_all, half_h in (
            (0.00125, 120, 160, 40, 100, 20.0),
            (0.0025, 60, 80, 20, 50, 10.0),
        ):
            nx = int(math.ceil((x1 - x0) / res))
            ny = int(math.ceil((y1 - y0) / res))
            if nx < wx_all or ny < wy_all or nx > 450 or ny > 450:
                continue
            ix = np.floor((xs - x0) / res).astype(np.int64)
            iy = np.floor((ys - y0) / res).astype(np.int64)
            valid = (ix >= 0) & (ix < nx) & (iy >= 0) & (iy < ny)
            ix = ix[valid]
            iy = iy[valid]
            if len(ix) == 0:
                continue
            occ = np.zeros((nx, ny), dtype=np.int64)
            occ[ix, iy] = 1
            ii = np.zeros((nx + 1, ny + 1), dtype=np.int64)
            ii[1:, 1:] = np.cumsum(np.cumsum(occ, axis=0), axis=1)
            sx_cnt = nx - wx_all + 1
            sy_cnt = ny - wy_all + 1
            h_sum = (
                ii[wx_all:wx_all + sx_cnt, wy_handle:wy_handle + sy_cnt]
                - ii[0:sx_cnt, wy_handle:wy_handle + sy_cnt]
                - ii[wx_all:wx_all + sx_cnt, 0:sy_cnt]
                + ii[0:sx_cnt, 0:sy_cnt]
            )
            k_sum = (
                ii[wx_all:wx_all + sx_cnt, wy_all:wy_all + sy_cnt]
                - ii[wx_hook0:wx_hook0 + sx_cnt, wy_all:wy_all + sy_cnt]
                - ii[wx_all:wx_all + sx_cnt, wy_handle:wy_handle + sy_cnt]
                + ii[wx_hook0:wx_hook0 + sx_cnt, wy_handle:wy_handle + sy_cnt]
            )
            scores = h_sum + k_sum
            max_score = int(np.max(scores))
            if max_score >= 10:
                tol = 0 if max_score < 50 else max(1, int(0.005 * max_score))
                best_sx, best_sy = np.where(scores >= max_score - tol)
                tool_x = x0 + float(np.mean(best_sx)) * res
                tool_y = y0 + (float(np.mean(best_sy)) + half_h) * res
                fitted = True
                break
        if not fitted:
            x_min = float(np.percentile(xs, 0.5))
            x_max = float(np.percentile(xs, 99.5))
            tool_x = 0.5 * (x_min + (x_max - 0.2))
            handle = top[top[:, 0] < tool_x + 0.14]
            if len(handle) >= 10:
                hy_min = float(np.percentile(handle[:, 1], 1.0))
                hy_max = float(np.percentile(handle[:, 1], 99.0))
                tool_y = 0.5 * (hy_min + hy_max)
            else:
                y_min = float(np.percentile(ys, 0.5))
                y_max = float(np.percentile(ys, 99.5))
                tool_y = 0.5 * (y_min + 0.025 + (y_max - 0.1))
        ctx['tool_xyz'] = np.array([tool_x, tool_y, tool_z], dtype=float)
    else:
        red_res = robot.find_color('red')
        if red_res is not None:
            ctx['tool_xyz'] = np.array(red_res[0], dtype=float)
        else:
            ctx['tool_xyz'] = None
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
    if tool_xyz is None:
        return
    tx, ty, tz = float(tool_xyz[0]), float(tool_xyz[1]), float(tool_xyz[2])
    grasp_dx = 0.03
    grasp_y = ty
    grasp_z = tz
    lift_z = tz + 0.1
    robot.open()
    placed = False
    for dx in (0.03, 0.04, 0.05, 0.06, 0.07):
        cand_x = tx + dx
        for lz in (tz + 0.1, tz + 0.08, tz + 0.065):
            if robot.move([cand_x, grasp_y, lz], 0.0):
                for gz in (tz, tz + 0.004, tz - 0.004):
                    if robot.move([cand_x, grasp_y, gz], 0.0):
                        grasp_dx = dx
                        grasp_z = gz
                        lift_z = lz
                        placed = True
                        break
                if placed:
                    break
                robot.move([cand_x, grasp_y, lz], 0.0)
        if placed:
            break
    robot.close()
    for lz in (lift_z, tz + 0.1, tz + 0.08, tz + 0.065):
        if robot.move([tx + grasp_dx, grasp_y, lz], 0.0):
            lift_z = lz
            break
    ctx['grasp_dx'] = grasp_dx
    ctx['grasp_z'] = grasp_z
    ctx['lift_z'] = lift_z
    ctx['hook_dx_inner'] = 0.15 - grasp_dx
    ctx['hook_dx_outer'] = 0.2 - grasp_dx
    ctx['hook_dy'] = 0.0625
    ctx['down_z'] = tz + 0.008

def hook(robot, ctx):
    cube_xyz = ctx['cube_xyz']
    tool_xyz = ctx['tool_xyz']
    if cube_xyz is None or tool_xyz is None:
        return
    cx, cy = float(cube_xyz[0]), float(cube_xyz[1])
    cyaw = float(ctx.get('cube_yaw', 0.0))
    half_x = 0.02 * (abs(math.cos(cyaw)) + abs(math.sin(cyaw)))
    hook_dx_inner = ctx['hook_dx_inner']
    lift_z = ctx['lift_z']
    down_z = ctx['down_z']
    tz = float(tool_xyz[2])
    hook_x = None
    chosen_hook_dy = ctx['hook_dy']
    chosen_lift_z = lift_z
    for dy in (0.0625, 0.058, 0.052):
        cand_y = cy - dy
        for margin in (0.025, 0.018, 0.012, 0.006, 0.002):
            cand_x = cx + half_x + margin - hook_dx_inner
            ok_lift = False
            for lz in (lift_z, tz + 0.08, tz + 0.065):
                if robot.move([cand_x, cand_y, lz], 0.0):
                    chosen_lift_z = lz
                    ok_lift = True
                    break
            if ok_lift:
                if robot.move([cand_x, cand_y, down_z], 0.0):
                    hook_x = cand_x
                    chosen_hook_dy = dy
                    break
                robot.move([cand_x, cand_y, chosen_lift_z], 0.0)
        if hook_x is not None:
            break
    if hook_x is None:
        chosen_hook_dy = 0.0625
        hook_x = cx + half_x + 0.015 - hook_dx_inner
        robot.move([hook_x, cy - chosen_hook_dy, down_z], 0.0)
    ctx['hook_x'] = hook_x
    ctx['hook_y'] = cy - chosen_hook_dy
    ctx['hook_dy'] = chosen_hook_dy
    ctx['lift_z'] = chosen_lift_z

def pull(robot, ctx):
    if ctx.get('tool_xyz') is None or ctx.get('cube_xyz') is None:
        return
    base_x = -0.615
    base_y = 0.0
    tz = float(ctx['tool_xyz'][2])
    hook_dx_inner = ctx['hook_dx_inner']
    hook_x = ctx['hook_x']
    hook_y = ctx['hook_y']
    down_z = ctx['down_z']
    lift_z = ctx['lift_z']
    hook_dy = ctx['hook_dy']
    for attempt in range(3):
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
        steps = max(1, int(math.ceil(dist_x / 0.05)))
        curr_x = hook_x
        for i in range(1, steps + 1):
            nx = hook_x + (target_x - hook_x) * (i / float(steps))
            if robot.move([nx, hook_y, down_z], 0.0):
                curr_x = nx
        for lz in (lift_z, tz + 0.1, tz + 0.08, tz + 0.065):
            if robot.move([curr_x, hook_y, lz], 0.0):
                lift_z = lz
                break
        cleared = False
        for dy_clear in (0.1, 0.07, 0.05):
            if robot.move([curr_x, hook_y - dy_clear, lift_z], 0.0):
                cleared = True
                break
        if not cleared:
            robot.move([curr_x + 0.05, hook_y, lift_z], 0.0)
        res = robot.find_color('blue')
        if res is None:
            robot.move([curr_x, hook_y - 0.12, lift_z], 0.0)
            res = robot.find_color('blue')
        if res is None:
            break
        new_cube_xyz, new_cube_yaw = res
        ncx, ncy = float(new_cube_xyz[0]), float(new_cube_xyz[1])
        nyaw = float(new_cube_yaw)
        ctx['cube_xyz'] = np.array(new_cube_xyz, dtype=float)
        ctx['cube_yaw'] = nyaw
        dist_from_base = math.hypot(ncx - base_x, ncy - base_y)
        if dist_from_base < 0.52 or attempt == 2:
            break
        nhalf_x = 0.02 * (abs(math.cos(nyaw)) + abs(math.sin(nyaw)))
        rehooked = False
        for dy_cand in (0.0625, 0.058, 0.052):
            cand_y = ncy - dy_cand
            for margin in (0.025, 0.016, 0.008, 0.003):
                cand_x = ncx + nhalf_x + margin - hook_dx_inner
                ok_lift = False
                for lz in (lift_z, tz + 0.08, tz + 0.065):
                    if robot.move([cand_x, cand_y, lz], 0.0):
                        lift_z = lz
                        ok_lift = True
                        break
                if ok_lift:
                    if robot.move([cand_x, cand_y, down_z], 0.0):
                        hook_x = cand_x
                        hook_y = cand_y
                        hook_dy = dy_cand
                        rehooked = True
                        break
                    robot.move([cand_x, cand_y, lift_z], 0.0)
            if rehooked:
                break
        if not rehooked:
            break
    ctx['hook_x'] = hook_x
    ctx['hook_y'] = hook_y
    ctx['hook_dy'] = hook_dy
    ctx['lift_z'] = lift_z