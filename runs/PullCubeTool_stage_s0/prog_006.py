def perceive(robot, ctx):
    pts = robot.color_points('red')
    if pts is not None and len(pts) > 0:
        pts = np.asarray(pts, dtype=float)
        if pts.ndim == 2 and pts.shape[1] >= 3:
            pts = pts[:, :3]
            finite = np.all(np.isfinite(pts), axis=1)
            pts = pts[finite]
        else:
            pts = np.zeros((0, 3), dtype=float)
    else:
        pts = np.zeros((0, 3), dtype=float)
    if len(pts) == 0:
        res_tool = robot.find_color('red')
        if res_tool is not None:
            t_est = np.array(res_tool[0], dtype=float)
            ctx['tool_xyz'] = np.array([t_est[0] - 0.1205, t_est[1] - 0.017, t_est[2]], dtype=float)
            ctx['tool_yaw'] = 0.0
        else:
            ctx['tool_xyz'] = None
            ctx['tool_yaw'] = 0.0
    else:
        if len(pts) >= 20:
            xy = pts[:, :2]
            r_lo = np.percentile(xy, 1, axis=0) - 0.01
            r_hi = np.percentile(xy, 99, axis=0) + 0.01
            if r_hi[0] - r_lo[0] > 0.25 or r_hi[1] - r_lo[1] > 0.25:
                nx_c = min(60, max(1, int(math.ceil((r_hi[0] - r_lo[0]) / 0.05))))
                ny_c = min(60, max(1, int(math.ceil((r_hi[1] - r_lo[1]) / 0.05))))
                h2, ex, ey = np.histogram2d(xy[:, 0], xy[:, 1], bins=(nx_c, ny_c), range=[[float(r_lo[0]), float(r_hi[0])], [float(r_lo[1]), float(r_hi[1])]])
                pbi, pbj = np.unravel_index(int(np.argmax(h2)), h2.shape)
                cx0 = 0.5 * (float(ex[pbi]) + float(ex[pbi + 1]))
                cy0 = 0.5 * (float(ey[pbj]) + float(ey[pbj + 1]))
                keep = (np.abs(xy[:, 0] - cx0) < 0.24) & (np.abs(xy[:, 1] - cy0) < 0.24)
                if int(np.sum(keep)) >= 10:
                    pts = pts[keep]
        z = pts[:, 2]
        z_lo = float(np.percentile(z, 1))
        z_hi = float(np.percentile(z, 99))
        if z_hi - z_lo > 0.004 and len(pts) >= 20:
            nbins = max(3, min(100, int(math.ceil((z_hi - z_lo) / 0.003))))
            hist, edges = np.histogram(z, bins=nbins, range=(z_lo, z_hi))
            max_h = int(np.max(hist))
            thresh = max(3, int(0.08 * max_h))
            good_bins = np.where(hist >= thresh)[0]
            if len(good_bins) > 0:
                k = int(good_bins[-1])
                if k > 0 and hist[k - 1] > hist[k]:
                    k -= 1
                z_peak = 0.5 * (float(edges[k]) + float(edges[k + 1]))
            else:
                z_peak = float(np.percentile(z, 95))
        else:
            z_peak = float(np.median(z))
        top = pts[np.abs(pts[:, 2] - z_peak) <= 0.008]
        if len(top) < 15:
            z_top_fb = float(np.percentile(pts[:, 2], 98))
            top = pts[pts[:, 2] >= z_top_fb - 0.015]
        if len(top) < 10:
            top = pts
        top_tight = pts[np.abs(pts[:, 2] - z_peak) <= 0.005]
        if len(top_tight) >= 10:
            z_top = float(np.median(top_tight[:, 2]))
        else:
            z_top = float(np.median(top[:, 2]))
        tool_z = z_top - 0.025
        fit_pts = top
        if len(fit_pts) >= 10:
            span_x = float(np.percentile(fit_pts[:, 0], 99) - np.percentile(fit_pts[:, 0], 1))
            span_y = float(np.percentile(fit_pts[:, 1], 99) - np.percentile(fit_pts[:, 1], 1))
        else:
            span_x = 0.0
            span_y = 0.0
        if len(fit_pts) < 25 or span_x < 0.16 or span_y < 0.095:
            body = pts[(pts[:, 2] >= z_top - 0.046) & (pts[:, 2] <= z_top + 0.008)]
            if len(body) > len(fit_pts):
                fit_pts = body
        x_min = float(np.percentile(fit_pts[:, 0], 0.5))
        x_max = float(np.percentile(fit_pts[:, 0], 99.5))
        y_min = float(np.percentile(fit_pts[:, 1], 0.5))
        y_max = float(np.percentile(fit_pts[:, 1], 99.5))
        res = 0.0025 if len(fit_pts) >= 150 else 0.005
        if x_max - x_min > 0.6 or y_max - y_min > 0.6:
            res = 0.005
            mx = float(np.median(fit_pts[:, 0]))
            my = float(np.median(fit_pts[:, 1]))
            near = (np.abs(fit_pts[:, 0] - mx) < 0.28) & (np.abs(fit_pts[:, 1] - my) < 0.28)
            if int(np.sum(near)) >= 10:
                fit_pts = fit_pts[near]
                x_min = float(np.percentile(fit_pts[:, 0], 0.5))
                x_max = float(np.percentile(fit_pts[:, 0], 99.5))
                y_min = float(np.percentile(fit_pts[:, 1], 0.5))
                y_max = float(np.percentile(fit_pts[:, 1], 99.5))
        w1 = int(round(0.15 / res))
        w2 = int(round(0.05 / res))
        h_neg = int(round(0.025 / res))
        h_handle_pos = int(round(0.025 / res))
        h_hook_pos = int(round(0.1 / res))
        w_tot = w1 + w2
        h_tot = h_neg + h_hook_pos
        h_span = h_neg + h_handle_pos
        pad = 0.04
        x0 = x_min - pad
        y0 = y_min - pad
        nx = int(math.ceil((x_max + pad - x0) / res)) + 1
        ny = int(math.ceil((y_max + pad - y0) / res)) + 1
        if nx < w_tot + 10:
            x0 -= 0.5 * (w_tot + 10 - nx) * res
            nx = w_tot + 10
        if ny < h_tot + 10:
            y0 -= 0.5 * (h_tot + 10 - ny) * res
            ny = h_tot + 10
        ix = np.floor((fit_pts[:, 0] - x0) / res).astype(int)
        iy = np.floor((fit_pts[:, 1] - y0) / res).astype(int)
        valid = (ix >= 0) & (ix < nx) & (iy >= 0) & (iy < ny)
        occ = np.zeros((nx, ny), dtype=np.int32)
        occ[ix[valid], iy[valid]] = 1
        sat = np.zeros((nx + 1, ny + 1), dtype=np.int32)
        sat[1:, 1:] = np.cumsum(np.cumsum(occ, axis=0), axis=1)
        ni = nx - w_tot
        nj = ny - h_tot
        s1 = sat[w1:w1 + ni, h_span:h_span + nj] - sat[0:ni, h_span:h_span + nj] - sat[w1:w1 + ni, 0:nj] + sat[0:ni, 0:nj]
        s2 = sat[w_tot:w_tot + ni, h_tot:h_tot + nj] - sat[w1:w1 + ni, h_tot:h_tot + nj] - sat[w_tot:w_tot + ni, 0:nj] + sat[w1:w1 + ni, 0:nj]
        score = s1 + s2
        best_score = int(np.max(score))
        if best_score > 0:
            bi, bj = np.where(score == best_score)
            tx0 = x0 + 0.5 * (float(np.min(bi)) + float(np.max(bi))) * res
            ty0 = y0 + (0.5 * (float(np.min(bj)) + float(np.max(bj))) + h_neg) * res
        else:
            tx0 = 0.5 * (x_min + (x_max - 0.2))
            handle = fit_pts[fit_pts[:, 0] < tx0 + 0.14]
            if len(handle) >= 10:
                hy_min = float(np.percentile(handle[:, 1], 1.0))
                hy_max = float(np.percentile(handle[:, 1], 99.0))
                ty0 = 0.5 * (hy_min + hy_max)
            else:
                ty0 = 0.5 * (y_min + 0.025 + (y_max - 0.1))
        tool_x = tx0
        tool_y = ty0
        res_f = 0.001
        w1_f = 150
        w_tot_f = 200
        h_neg_f = 25
        h_span_f = 50
        h_tot_f = 125
        margin_px = 25
        x0_f = tx0 - margin_px * res_f
        y0_f = ty0 - (h_neg_f + margin_px) * res_f
        nx_f = w_tot_f + 2 * margin_px + 1
        ny_f = h_tot_f + 2 * margin_px + 1
        ix_f = np.floor((fit_pts[:, 0] - x0_f) / res_f).astype(int)
        iy_f = np.floor((fit_pts[:, 1] - y0_f) / res_f).astype(int)
        valid_f = (ix_f >= 0) & (ix_f < nx_f) & (iy_f >= 0) & (iy_f < ny_f)
        if int(np.sum(valid_f)) >= 5:
            flat_f = ix_f[valid_f] * ny_f + iy_f[valid_f]
            cnt_f = np.bincount(flat_f, minlength=nx_f * ny_f).reshape((nx_f, ny_f))
            sat_f = np.zeros((nx_f + 1, ny_f + 1), dtype=np.int32)
            sat_f[1:, 1:] = np.cumsum(np.cumsum(cnt_f, axis=0), axis=1)
            ni_f = nx_f - w_tot_f
            nj_f = ny_f - h_tot_f
            s1_f = sat_f[w1_f:w1_f + ni_f, h_span_f:h_span_f + nj_f] - sat_f[0:ni_f, h_span_f:h_span_f + nj_f] - sat_f[w1_f:w1_f + ni_f, 0:nj_f] + sat_f[0:ni_f, 0:nj_f]
            s2_f = sat_f[w_tot_f:w_tot_f + ni_f, h_tot_f:h_tot_f + nj_f] - sat_f[w1_f:w1_f + ni_f, h_tot_f:h_tot_f + nj_f] - sat_f[w_tot_f:w_tot_f + ni_f, 0:nj_f] + sat_f[w1_f:w1_f + ni_f, 0:nj_f]
            score_f = s1_f + s2_f
            best_f = int(np.max(score_f))
            if best_f > 0:
                bi_f, bj_f = np.where(score_f == best_f)
                tool_x = x0_f + 0.5 * (float(np.min(bi_f)) + float(np.max(bi_f))) * res_f
                tool_y = y0_f + (0.5 * (float(np.min(bj_f)) + float(np.max(bj_f))) + h_neg_f) * res_f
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
    tx, ty, tz = (float(tool_xyz[0]), float(tool_xyz[1]), float(tool_xyz[2]))
    grasp_dx = 0.03
    grasp_y = ty
    grasp_z = tz
    lift_z = tz + 0.1
    robot.open()
    for dx in (0.03, 0.04, 0.05):
        cand_x = tx + dx
        if robot.move([cand_x, grasp_y, lift_z], 0.0):
            if robot.move([cand_x, grasp_y, grasp_z], 0.0):
                grasp_dx = dx
                break
            robot.move([cand_x, grasp_y, lift_z], 0.0)
    robot.close()
    robot.move([tx + grasp_dx, grasp_y, lift_z], 0.0)
    ctx['grasp_dx'] = grasp_dx
    ctx['lift_z'] = lift_z
    ctx['hook_dx_inner'] = 0.15 - grasp_dx
    ctx['hook_dx_outer'] = 0.2 - grasp_dx
    ctx['hook_dy'] = 0.058
    ctx['down_z'] = tz + 0.008

def hook(robot, ctx):
    cube_xyz = ctx['cube_xyz']
    cx, cy = (float(cube_xyz[0]), float(cube_xyz[1]))
    hook_dx_inner = ctx['hook_dx_inner']
    hook_dy = ctx['hook_dy']
    lift_z = ctx['lift_z']
    down_z = ctx['down_z']
    tz = float(ctx['tool_xyz'][2])
    hook_y = cy - hook_dy
    hook_x = None
    chosen_lift_z = lift_z
    for margin in (0.025, 0.018, 0.012, 0.006, 0.002):
        cand_x = cx + 0.02 + margin - hook_dx_inner
        ok_lift = False
        for lz in (lift_z, tz + 0.08, tz + 0.065):
            if robot.move([cand_x, hook_y, lz], 0.0):
                chosen_lift_z = lz
                ok_lift = True
                break
        if ok_lift:
            if robot.move([cand_x, hook_y, down_z], 0.0):
                hook_x = cand_x
                break
            robot.move([cand_x, hook_y, chosen_lift_z], 0.0)
    if hook_x is None:
        hook_x = cx + 0.02 + 0.015 - hook_dx_inner
        robot.move([hook_x, hook_y, down_z], 0.0)
    ctx['hook_x'] = hook_x
    ctx['hook_y'] = hook_y
    ctx['lift_z'] = chosen_lift_z

def pull(robot, ctx):
    base_x = -0.615
    base_y = 0.0
    hook_dx_inner = float(ctx['hook_dx_inner'])
    hook_x = float(ctx['hook_x'])
    hook_y = float(ctx['hook_y'])
    down_z = float(ctx['down_z'])
    lift_z = float(ctx['lift_z'])
    hook_dy = float(ctx['hook_dy'])
    tz = float(ctx['tool_xyz'][2]) if ctx.get('tool_xyz') is not None else down_z - 0.008
    used_dy = hook_dy
    pull_z = down_z
    for attempt in range(3):
        cube_y = hook_y + used_dy
        desired_dist = 0.48
        dy_base = abs(cube_y - base_y)
        if dy_base < desired_dist:
            target_cx = base_x + math.sqrt(desired_dist * desired_dist - dy_base * dy_base)
        else:
            target_cx = base_x + 0.315
        target_cx = max(target_cx, base_x + 0.315)
        target_x = target_cx + 0.02 - hook_dx_inner
        if target_x > hook_x:
            target_x = hook_x
        curr_x = hook_x
        active_z = pull_z
        moved = False
        z_alts = (down_z + 0.006, down_z + 0.012)
        while curr_x > target_x + 0.004:
            rem = curr_x - target_x
            s_big = min(0.05, rem)
            s_small = min(0.025, rem)
            step_ok = False
            nx_big = curr_x - s_big
            if robot.move([nx_big, hook_y, active_z], 0.0):
                curr_x = nx_big
                moved = True
                step_ok = True
            elif s_small < s_big - 0.005:
                nx_small = curr_x - s_small
                if robot.move([nx_small, hook_y, active_z], 0.0):
                    curr_x = nx_small
                    moved = True
                    step_ok = True
                else:
                    for zc in z_alts:
                        if zc > active_z + 0.001 and robot.move([nx_small, hook_y, zc], 0.0):
                            curr_x = nx_small
                            active_z = zc
                            moved = True
                            step_ok = True
                            break
            else:
                for zc in z_alts:
                    if zc > active_z + 0.001 and robot.move([nx_big, hook_y, zc], 0.0):
                        curr_x = nx_big
                        active_z = zc
                        moved = True
                        step_ok = True
                        break
            if not step_ok:
                break
        clear_z = lift_z
        if not robot.move([curr_x, hook_y, clear_z], 0.0):
            for lz in (tz + 0.08, tz + 0.065, active_z + 0.04):
                if robot.move([curr_x, hook_y, lz], 0.0):
                    clear_z = lz
                    break
            else:
                clear_z = active_z
        cleared = False
        for cp in ([curr_x, hook_y - 0.1, clear_z], [curr_x, hook_y - 0.06, clear_z], [curr_x + 0.07, hook_y, clear_z]):
            if robot.move(cp, 0.0):
                cleared = True
                break
        res = robot.find_color('blue')
        if res is None and cleared:
            for cp in ([curr_x + 0.08, hook_y - 0.08, clear_z], [curr_x + 0.1, hook_y, clear_z]):
                if robot.move(cp, 0.0):
                    break
            res = robot.find_color('blue')
        if res is None:
            break
        new_cube_xyz = res[0]
        ncx, ncy = (float(new_cube_xyz[0]), float(new_cube_xyz[1]))
        dist_from_base = math.hypot(ncx - base_x, ncy - base_y)
        if dist_from_base < 0.55 or attempt == 2:
            break
        if ncy < 0.0:
            dy_cands = (0.048, 0.058) if not moved else (used_dy, 0.048)
        else:
            dy_cands = (0.074, 0.066, 0.058) if not moved else (used_dy, 0.074)
        lz_cands = (lift_z, tz + 0.08, tz + 0.065)
        rehooked = False
        for dy_c in dy_cands:
            cand_y = ncy - dy_c
            for margin in (0.025, 0.015, 0.008):
                cand_x = ncx + 0.02 + margin - hook_dx_inner
                ok_lz = None
                for lz in lz_cands:
                    if robot.move([cand_x, cand_y, lz], 0.0):
                        ok_lz = lz
                        break
                if ok_lz is not None:
                    for dz in (down_z, down_z + 0.006):
                        if robot.move([cand_x, cand_y, dz], 0.0):
                            hook_x = cand_x
                            hook_y = cand_y
                            used_dy = dy_c
                            lift_z = ok_lz
                            pull_z = dz
                            rehooked = True
                            break
                    if rehooked:
                        break
                    robot.move([cand_x, cand_y, ok_lz], 0.0)
            if rehooked:
                break
        if not rehooked:
            break