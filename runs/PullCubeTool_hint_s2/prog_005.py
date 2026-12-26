def perceive(robot, ctx):
    pts = np.asarray(robot.color_points('red'), dtype=float)
    if pts.ndim != 2 or pts.shape[1] < 3 or len(pts) == 0:
        ctx['tool_xyz'] = None
        ctx['tool_yaw'] = 0.0
        cube_res = robot.find_color('blue')
        ctx['cube_xyz'] = np.array(cube_res[0], dtype=float) if cube_res is not None else None
        ctx['cube_yaw'] = float(cube_res[1]) if cube_res is not None else 0.0
        return

    pts = pts[np.isfinite(pts).all(axis=1)]
    if len(pts) == 0:
        ctx['tool_xyz'] = None
        ctx['tool_yaw'] = 0.0
        cube_res = robot.find_color('blue')
        ctx['cube_xyz'] = np.array(cube_res[0], dtype=float) if cube_res is not None else None
        ctx['cube_yaw'] = float(cube_res[1]) if cube_res is not None else 0.0
        return

    zs = pts[:, 2]
    z_lo = float(np.percentile(zs, 40))
    z_hi = float(np.percentile(zs, 99.9))
    if z_hi - z_lo < 0.004:
        z_top = float(np.median(zs))
    else:
        n_bins = min(200, max(5, int(math.ceil((z_hi - z_lo) / 0.002))))
        counts, edges = np.histogram(zs, bins=n_bins, range=(z_lo, z_hi))
        cfloat = counts.astype(float)
        if n_bins >= 3:
            padded_c = np.pad(cfloat, 1, mode='edge')
            smooth = 0.25 * padded_c[:-2] + 0.5 * padded_c[1:-1] + 0.25 * padded_c[2:]
        else:
            smooth = cfloat
        max_s = float(np.max(smooth))
        thresh = max(3.0, 0.25 * max_s)
        peak_idx = int(np.argmax(smooth))
        found_peak = False
        for idx in range(len(smooth) - 1, -1, -1):
            if smooth[idx] >= thresh:
                left_ok = (idx == 0) or (smooth[idx] >= smooth[idx - 1])
                right_ok = (idx == len(smooth) - 1) or (smooth[idx] >= smooth[idx + 1])
                if left_ok and right_ok:
                    peak_idx = idx
                    found_peak = True
                    break
        if not found_peak:
            for idx in range(len(smooth) - 1, -1, -1):
                if smooth[idx] >= thresh:
                    peak_idx = idx
                    break
        z_peak = 0.5 * (float(edges[peak_idx]) + float(edges[peak_idx + 1]))
        band = zs[(zs >= z_peak - 0.008) & (zs <= z_peak + 0.008)]
        z_top = float(np.median(band)) if len(band) >= 5 else z_peak

    tool_z = z_top - 0.025

    top = pts[(zs >= z_top - 0.010) & (zs <= z_top + 0.010)]
    if len(top) < 15:
        top = pts[(zs >= z_top - 0.018) & (zs <= z_top + 0.012)]
    if len(top) < 15:
        top = pts
    body = pts[(zs >= z_top - 0.042) & (zs <= z_top + 0.010)]
    if len(body) < 15:
        body = top

    xy_top = top[:, :2]
    xy_body = body[:, :2]

    anchor = np.median(xy_top, axis=0)
    if len(xy_top) >= 25:
        c_res = 0.04
        cx0 = float(np.min(xy_top[:, 0]))
        cy0 = float(np.min(xy_top[:, 1]))
        cix = np.floor((xy_top[:, 0] - cx0) / c_res).astype(int)
        ciy = np.floor((xy_top[:, 1] - cy0) / c_res).astype(int)
        cnx = int(np.max(cix)) + 1
        cny = int(np.max(ciy)) + 1
        if cnx <= 200 and cny <= 200:
            cgrid = np.zeros((cnx, cny), dtype=int)
            np.add.at(cgrid, (cix, ciy), 1)
            bi, bj = np.unravel_index(int(np.argmax(cgrid)), cgrid.shape)
            anchor = np.array([cx0 + (bi + 0.5) * c_res, cy0 + (bj + 0.5) * c_res], dtype=float)

    d_top = np.hypot(xy_top[:, 0] - anchor[0], xy_top[:, 1] - anchor[1])
    k_top = xy_top[d_top < 0.28]
    if len(k_top) >= 15:
        xy_top = k_top

    if len(xy_top) >= 40:
        dres = 0.01
        dx0 = float(np.min(xy_top[:, 0]))
        dy0 = float(np.min(xy_top[:, 1]))
        dix = np.floor((xy_top[:, 0] - dx0) / dres).astype(int)
        diy = np.floor((xy_top[:, 1] - dy0) / dres).astype(int)
        dnx = int(np.max(dix)) + 1
        dny = int(np.max(diy)) + 1
        if dnx <= 80 and dny <= 80:
            dgrid = np.zeros((dnx, dny), dtype=int)
            np.add.at(dgrid, (dix, diy), 1)
            padded = np.pad(dgrid, 1, mode='constant')
            nbr = (
                padded[:-2, :-2] + padded[:-2, 1:-1] + padded[:-2, 2:]
                + padded[1:-1, :-2] + padded[1:-1, 1:-1] + padded[1:-1, 2:]
                + padded[2:, :-2] + padded[2:, 1:-1] + padded[2:, 2:]
            )
            ok = nbr[dix, diy] >= 2
            if int(np.sum(ok)) >= max(15, int(0.5 * len(xy_top))):
                xy_top = xy_top[ok]

    med_top = np.median(xy_top, axis=0)
    d_body = np.hypot(xy_body[:, 0] - med_top[0], xy_body[:, 1] - med_top[1])
    k_body = xy_body[d_body < 0.28]
    if len(k_body) >= 15:
        xy_body = k_body

    x_min = float(np.percentile(xy_top[:, 0], 1.0))
    x_max = float(np.percentile(xy_top[:, 0], 99.0))
    tx0 = 0.5 * (x_min + (x_max - 0.20))

    ty_cands = []
    handle_pts = xy_top[xy_top[:, 0] < tx0 + 0.135]
    if len(handle_pts) >= 10:
        hy_min = float(np.percentile(handle_pts[:, 1], 1.5))
        hy_max = float(np.percentile(handle_pts[:, 1], 98.5))
        ty_cands.append(0.5 * (hy_min + hy_max))
    hook_pts = xy_top[xy_top[:, 0] > tx0 + 0.155]
    if len(hook_pts) >= 10:
        ty_cands.append(float(np.percentile(hook_pts[:, 1], 99.0)) - 0.10)
    ty_cands.append(float(np.percentile(xy_top[:, 1], 1.0)) + 0.025)
    ty0 = float(np.median(ty_cands))

    tool_x = tx0
    tool_y = ty0
    coarse_ok = False

    res = 0.005
    nx1 = 30
    nx_tot = 40
    ny_handle = 10
    ny_tot = 25
    pad = 0.06
    gx0 = float(np.min(xy_top[:, 0])) - pad
    gy0 = float(np.min(xy_top[:, 1])) - pad
    gnx = int(math.ceil((float(np.max(xy_top[:, 0])) + pad - gx0) / res)) + 1
    gny = int(math.ceil((float(np.max(xy_top[:, 1])) + pad - gy0) / res)) + 1

    if gnx >= nx_tot and gny >= ny_tot and gnx <= 200 and gny <= 200:
        ix = np.clip(np.floor((xy_top[:, 0] - gx0) / res).astype(int), 0, gnx - 1)
        iy = np.clip(np.floor((xy_top[:, 1] - gy0) / res).astype(int), 0, gny - 1)
        occ_top = np.zeros((gnx, gny), dtype=int)
        occ_top[ix, iy] = 1
        if gnx >= 3 and gny >= 3:
            inner_nbr = (
                occ_top[:-2, 1:-1] + occ_top[2:, 1:-1] + occ_top[1:-1, :-2] + occ_top[1:-1, 2:]
            )
            fill_mask = (occ_top[1:-1, 1:-1] == 0) & (inner_nbr >= 3)
            occ_top[1:-1, 1:-1][fill_mask] = 1

        bix = np.floor((xy_body[:, 0] - gx0) / res).astype(int)
        biy = np.floor((xy_body[:, 1] - gy0) / res).astype(int)
        b_ok = (bix >= 0) & (bix < gnx) & (biy >= 0) & (biy < gny)
        occ_body = np.zeros((gnx, gny), dtype=int)
        occ_body[bix[b_ok], biy[b_ok]] = 1

        wgrid = occ_top.astype(float) + 0.25 * occ_body.astype(float)
        ps = np.zeros((gnx + 1, gny + 1), dtype=float)
        ps[1:, 1:] = np.cumsum(np.cumsum(wgrid, axis=0), axis=1)

        mx = gnx - nx_tot + 1
        my = gny - ny_tot + 1
        s1 = (
            ps[nx1:mx + nx1, ny_handle:my + ny_handle]
            - ps[0:mx, ny_handle:my + ny_handle]
            - ps[nx1:mx + nx1, 0:my]
            + ps[0:mx, 0:my]
        )
        s2 = (
            ps[nx_tot:mx + nx_tot, ny_tot:my + ny_tot]
            - ps[nx1:mx + nx1, ny_tot:my + ny_tot]
            - ps[nx_tot:mx + nx_tot, 0:my]
            + ps[nx1:mx + nx1, 0:my]
        )
        score = s1 + s2
        flat_idx = int(np.argmax(score))
        best_i, best_j = np.unravel_index(flat_idx, score.shape)
        best_score = float(score[best_i, best_j])

        i_lo = max(0, best_i - 2)
        i_hi = min(mx, best_i + 3)
        j_lo = max(0, best_j - 2)
        j_hi = min(my, best_j + 3)
        sub = score[i_lo:i_hi, j_lo:j_hi]
        mask = sub >= best_score - 0.5
        ri, rj = np.where(mask)
        if len(ri) > 0:
            tool_x = gx0 + float(np.mean(i_lo + ri)) * res
            tool_y = gy0 + float(np.mean(j_lo + rj)) * res + 0.025
        else:
            tool_x = gx0 + best_i * res
            tool_y = gy0 + best_j * res + 0.025
        coarse_ok = True

    if coarse_ok:
        res_f = 0.0025
        fnx1 = 60
        fnx_tot = 80
        fny_handle = 20
        fny_tot = 50
        fpad = 0.04
        fx0 = tool_x - fpad
        fy0 = tool_y - 0.025 - fpad
        fnx = fnx_tot + int(round(2.0 * fpad / res_f)) + 1
        fny = fny_tot + int(round(2.0 * fpad / res_f)) + 1

        tix = np.floor((xy_top[:, 0] - fx0) / res_f).astype(int)
        tiy = np.floor((xy_top[:, 1] - fy0) / res_f).astype(int)
        t_ok = (tix >= 0) & (tix < fnx) & (tiy >= 0) & (tiy < fny)
        cnt_top = np.zeros((fnx, fny), dtype=int)
        np.add.at(cnt_top, (tix[t_ok], tiy[t_ok]), 1)
        focc_top = (cnt_top > 0).astype(int)
        fw = np.minimum(cnt_top, 3).astype(float)
        if fnx >= 3 and fny >= 3:
            f_nbr = (
                focc_top[:-2, 1:-1] + focc_top[2:, 1:-1] + focc_top[1:-1, :-2] + focc_top[1:-1, 2:]
            )
            f_fill = (focc_top[1:-1, 1:-1] == 0) & (f_nbr >= 3)
            fw[1:-1, 1:-1][f_fill] = 1.0

        fbix = np.floor((xy_body[:, 0] - fx0) / res_f).astype(int)
        fbiy = np.floor((xy_body[:, 1] - fy0) / res_f).astype(int)
        fb_ok = (fbix >= 0) & (fbix < fnx) & (fbiy >= 0) & (fbiy < fny)
        focc_body = np.zeros((fnx, fny), dtype=int)
        focc_body[fbix[fb_ok], fbiy[fb_ok]] = 1

        fw = fw + 0.25 * focc_body.astype(float)
        fps = np.zeros((fnx + 1, fny + 1), dtype=float)
        fps[1:, 1:] = np.cumsum(np.cumsum(fw, axis=0), axis=1)

        fmx = fnx - fnx_tot + 1
        fmy = fny - fny_tot + 1
        fs1 = (
            fps[fnx1:fmx + fnx1, fny_handle:fmy + fny_handle]
            - fps[0:fmx, fny_handle:fmy + fny_handle]
            - fps[fnx1:fmx + fnx1, 0:fmy]
            + fps[0:fmx, 0:fmy]
        )
        fs2 = (
            fps[fnx_tot:fmx + fnx_tot, fny_tot:fmy + fny_tot]
            - fps[fnx1:fmx + fnx1, fny_tot:fmy + fny_tot]
            - fps[fnx_tot:fmx + fnx_tot, 0:fmy]
            + fps[fnx1:fmx + fnx1, 0:fmy]
        )
        fscore = fs1 + fs2
        fflat = int(np.argmax(fscore))
        fbi, fbj = np.unravel_index(fflat, fscore.shape)
        fbest = float(fscore[fbi, fbj])
        if fbest > 0.0:
            fi_lo = max(0, fbi - 3)
            fi_hi = min(fmx, fbi + 4)
            fj_lo = max(0, fbj - 3)
            fj_hi = min(fmy, fbj + 4)
            fsub = fscore[fi_lo:fi_hi, fj_lo:fj_hi]
            fmask = fsub >= fbest - 0.5
            fri, frj = np.where(fmask)
            if len(fri) > 0:
                tool_x = fx0 + float(np.mean(fi_lo + fri)) * res_f
                tool_y = fy0 + float(np.mean(fj_lo + frj)) * res_f + 0.025
            else:
                tool_x = fx0 + fbi * res_f
                tool_y = fy0 + fbj * res_f + 0.025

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
        try:
            bpts = np.asarray(robot.color_points('blue'), dtype=float)
            if bpts.ndim == 2 and bpts.shape[1] >= 3 and len(bpts) > 0:
                bpts = bpts[np.isfinite(bpts).all(axis=1)]
                if len(bpts) > 0:
                    bz_top = float(np.percentile(bpts[:, 2], 90))
                    btop = bpts[bpts[:, 2] >= bz_top - 0.01]
                    if len(btop) < 5:
                        btop = bpts
                    ctx['cube_xyz'] = np.array(
                        [float(np.median(btop[:, 0])), float(np.median(btop[:, 1])), bz_top - 0.02],
                        dtype=float,
                    )
        except Exception:
            pass


def grasp_tool(robot, ctx):
    tool_xyz = ctx['tool_xyz']
    tx, ty, tz = float(tool_xyz[0]), float(tool_xyz[1]), float(tool_xyz[2])

    grasp_dx = 0.03
    grasp_y = ty
    grasp_z = tz
    lift_z = tz + 0.10
    grasped = False

    robot.open()
    for dx in (0.025, 0.03, 0.04, 0.05, 0.06, 0.07):
        cand_x = tx + dx
        chosen_lz = None
        for lz in (tz + 0.10, tz + 0.08, tz + 0.12):
            if robot.move([cand_x, grasp_y, lz], 0.0):
                chosen_lz = lz
                break
        if chosen_lz is not None:
            for gz in (tz, tz + 0.006, tz + 0.012):
                if robot.move([cand_x, grasp_y, gz], 0.0):
                    grasp_dx = dx
                    grasp_z = gz
                    lift_z = chosen_lz
                    grasped = True
                    break
            if grasped:
                break
            robot.move([cand_x, grasp_y, chosen_lz], 0.0)

    robot.close()
    if not robot.move([tx + grasp_dx, grasp_y, lift_z], 0.0):
        for lz in (grasp_z + 0.08, grasp_z + 0.065):
            if robot.move([tx + grasp_dx, grasp_y, lz], 0.0):
                lift_z = lz
                break

    base_down_z = max(tz, grasp_z) + 0.006
    ctx['grasp_dx'] = grasp_dx
    ctx['grasp_x'] = tx + grasp_dx
    ctx['grasp_y'] = grasp_y
    ctx['grasp_z'] = grasp_z
    ctx['lift_z'] = lift_z
    ctx['hook_dx_inner'] = 0.15 - grasp_dx
    ctx['hook_dx_outer'] = 0.20 - grasp_dx
    ctx['hook_dy'] = 0.0625
    ctx['down_z'] = base_down_z


def hook(robot, ctx):
    cube_xyz = ctx['cube_xyz']
    cx, cy = float(cube_xyz[0]), float(cube_xyz[1])
    cube_yaw = float(ctx.get('cube_yaw', 0.0))
    half_ext_x = 0.02 * (abs(math.cos(cube_yaw)) + abs(math.sin(cube_yaw)))

    hook_dx_inner = ctx['hook_dx_inner']
    lift_z = ctx['lift_z']
    tz = float(ctx['tool_xyz'][2])
    grasp_z = float(ctx.get('grasp_z', tz))
    base_down_z = max(tz, grasp_z) + 0.006
    start_x = float(ctx.get('grasp_x', ctx['tool_xyz'][0] + ctx['grasp_dx']))
    start_y = float(ctx.get('grasp_y', ctx['tool_xyz'][1]))

    dy_cands = [0.0625, 0.058, 0.067, 0.054, 0.071]

    hook_x = None
    hook_y = cy - dy_cands[0]
    chosen_dy = dy_cands[0]
    chosen_lift_z = lift_z
    chosen_down_z = base_down_z

    for hdy in dy_cands:
        cand_y = cy - hdy
        for margin in (0.028, 0.022, 0.016, 0.010, 0.004):
            cand_x = cx + half_ext_x + margin - hook_dx_inner
            ok_lift = False
            for lz in (lift_z, grasp_z + 0.08, grasp_z + 0.065):
                if robot.move([cand_x, cand_y, lz], 0.0):
                    chosen_lift_z = lz
                    ok_lift = True
                    break
                mid_x = 0.5 * (start_x + cand_x)
                mid_y = 0.5 * (start_y + cand_y)
                if robot.move([mid_x, mid_y, lz], 0.0):
                    if robot.move([cand_x, cand_y, lz], 0.0):
                        chosen_lift_z = lz
                        ok_lift = True
                        break
            if ok_lift:
                ok_down = False
                for dz in (base_down_z, base_down_z + 0.006, base_down_z + 0.012):
                    if robot.move([cand_x, cand_y, dz], 0.0):
                        chosen_down_z = dz
                        ok_down = True
                        break
                if ok_down:
                    hook_x = cand_x
                    hook_y = cand_y
                    chosen_dy = hdy
                    break
                robot.move([cand_x, cand_y, chosen_lift_z], 0.0)
        if hook_x is not None:
            break

    if hook_x is None:
        hook_y = cy - dy_cands[0]
        hook_x = cx + half_ext_x + 0.015 - hook_dx_inner
        robot.move([hook_x, hook_y, chosen_lift_z], 0.0)
        robot.move([hook_x, hook_y, chosen_down_z], 0.0)

    ctx['hook_x'] = hook_x
    ctx['hook_y'] = hook_y
    ctx['hook_dy'] = chosen_dy
    ctx['lift_z'] = chosen_lift_z
    ctx['down_z'] = chosen_down_z
    ctx['last_cx'] = cx
    ctx['last_cy'] = cy


def pull(robot, ctx):
    base_x = -0.615
    base_y = 0.0
    hook_dx_inner = float(ctx['hook_dx_inner'])
    grasp_dx = float(ctx['grasp_dx'])
    hook_x = float(ctx['hook_x'])
    hook_y = float(ctx['hook_y'])
    down_z = float(ctx['down_z'])
    lift_z = float(ctx['lift_z'])
    hook_dy = float(ctx['hook_dy'])
    tz = float(ctx['tool_xyz'][2])
    grasp_z = float(ctx.get('grasp_z', tz))
    base_down_z = max(tz, grasp_z) + 0.006
    last_cx = float(ctx.get('last_cx', ctx['cube_xyz'][0]))
    last_cy = float(ctx.get('last_cy', ctx['cube_xyz'][1]))

    def observe_cube(curr_pos_x, curr_pos_y, curr_lz):
        res = robot.find_color('blue')
        if res is not None:
            return np.array(res[0], dtype=float), float(res[1])
        for ox, oy, oz in (
            (curr_pos_x, curr_pos_y - 0.14, curr_lz),
            (curr_pos_x, curr_pos_y + 0.14, curr_lz),
            (curr_pos_x - 0.12, curr_pos_y, curr_lz + 0.02),
        ):
            if robot.move([ox, oy, oz], 0.0):
                res = robot.find_color('blue')
                if res is not None:
                    return np.array(res[0], dtype=float), float(res[1])
        try:
            bpts = np.asarray(robot.color_points('blue'), dtype=float)
            if bpts.ndim == 2 and bpts.shape[1] >= 3 and len(bpts) > 0:
                bpts = bpts[np.isfinite(bpts).all(axis=1)]
                if len(bpts) > 0:
                    bz_top = float(np.percentile(bpts[:, 2], 90))
                    btop = bpts[bpts[:, 2] >= bz_top - 0.01]
                    if len(btop) < 5:
                        btop = bpts
                    return (
                        np.array(
                            [float(np.median(btop[:, 0])), float(np.median(btop[:, 1])), bz_top - 0.02],
                            dtype=float,
                        ),
                        0.0,
                    )
        except Exception:
            pass
        return None

    def try_rehook(ncx, ncy, nyaw, start_x, start_y, dy_order):
        he_x = 0.02 * (abs(math.cos(nyaw)) + abs(math.sin(nyaw)))
        for hdy in dy_order:
            cand_y = ncy - hdy
            for margin in (0.028, 0.022, 0.016, 0.010, 0.004):
                cand_x = ncx + he_x + margin - hook_dx_inner
                ok_lz = None
                for lz in (lift_z, grasp_z + 0.08, grasp_z + 0.065):
                    if robot.move([cand_x, cand_y, lz], 0.0):
                        ok_lz = lz
                        break
                    mx = 0.5 * (start_x + cand_x)
                    my = 0.5 * (start_y + cand_y)
                    if robot.move([mx, my, lz], 0.0) and robot.move([cand_x, cand_y, lz], 0.0):
                        ok_lz = lz
                        break
                if ok_lz is not None:
                    for dz in (base_down_z, base_down_z + 0.006, base_down_z + 0.012):
                        if robot.move([cand_x, cand_y, dz], 0.0):
                            return cand_x, cand_y, hdy, ok_lz, dz
                    robot.move([cand_x, cand_y, ok_lz], 0.0)
        return None

    def try_lateral_push(ncx, ncy, nyaw, start_x, start_y):
        he_y = 0.02 * (abs(math.cos(nyaw)) + abs(math.sin(nyaw)))
        if ncy > 0.0:
            target_cy = max(0.0, ncy - 0.25)
            for hx_off in (0.12, 0.175, 0.08):
                px = ncx - (hx_off - grasp_dx)
                for margin in (0.028, 0.020, 0.012):
                    py_start = ncy + he_y + margin + 0.025
                    py_end = target_cy + he_y + 0.025
                    if py_start <= py_end:
                        continue
                    ok_lz = None
                    for lz in (lift_z, grasp_z + 0.08):
                        if robot.move([px, py_start, lz], 0.0):
                            ok_lz = lz
                            break
                        mx = 0.5 * (start_x + px)
                        my = 0.5 * (start_y + py_start)
                        if robot.move([mx, my, lz], 0.0) and robot.move([px, py_start, lz], 0.0):
                            ok_lz = lz
                            break
                    if ok_lz is not None:
                        ok_dz = None
                        for dz in (base_down_z, base_down_z + 0.006, base_down_z + 0.012):
                            if robot.move([px, py_start, dz], 0.0):
                                ok_dz = dz
                                break
                        if ok_dz is not None:
                            steps = max(1, int(math.ceil((py_start - py_end) / 0.035)))
                            cy_curr = py_start
                            for i in range(1, steps + 1):
                                ny = py_start + (py_end - py_start) * (i / float(steps))
                                if robot.move([px, ny, ok_dz], 0.0):
                                    cy_curr = ny
                                else:
                                    break
                            robot.move([px, cy_curr, ok_lz], 0.0)
                            return px, cy_curr, ok_lz
                        robot.move([px, py_start, ok_lz], 0.0)
        else:
            target_cy = min(0.0, ncy + 0.25)
            for hx_off in (0.08, 0.11, 0.05):
                px = ncx - (hx_off - grasp_dx)
                for margin in (0.028, 0.020, 0.012):
                    py_start = ncy - he_y - margin - 0.025
                    py_end = target_cy - he_y - 0.025
                    if py_start >= py_end:
                        continue
                    ok_lz = None
                    for lz in (lift_z, grasp_z + 0.08):
                        if robot.move([px, py_start, lz], 0.0):
                            ok_lz = lz
                            break
                        mx = 0.5 * (start_x + px)
                        my = 0.5 * (start_y + py_start)
                        if robot.move([mx, my, lz], 0.0) and robot.move([px, py_start, lz], 0.0):
                            ok_lz = lz
                            break
                    if ok_lz is not None:
                        ok_dz = None
                        for dz in (base_down_z, base_down_z + 0.006, base_down_z + 0.012):
                            if robot.move([px, py_start, dz], 0.0):
                                ok_dz = dz
                                break
                        if ok_dz is not None:
                            steps = max(1, int(math.ceil((py_end - py_start) / 0.035)))
                            cy_curr = py_start
                            for i in range(1, steps + 1):
                                ny = py_start + (py_end - py_start) * (i / float(steps))
                                if robot.move([px, ny, ok_dz], 0.0):
                                    cy_curr = ny
                                else:
                                    break
                            robot.move([px, cy_curr, ok_lz], 0.0)
                            return px, cy_curr, ok_lz
                        robot.move([px, py_start, ok_lz], 0.0)
        return None

    curr_tool_x = hook_x
    curr_tool_y = hook_y

    for attempt in range(4):
        cube_y = hook_y + hook_dy
        desired_dist = 0.40
        dy_base = abs(cube_y - base_y)
        if dy_base < desired_dist:
            target_cx = base_x + math.sqrt(desired_dist * desired_dist - dy_base * dy_base)
        else:
            target_cx = base_x + 0.15
        min_target_cx = -0.35 if dy_base < 0.40 else -0.42
        target_cx = max(target_cx, min_target_cx)
        target_x = target_cx + 0.02 - hook_dx_inner
        if target_x > hook_x:
            target_x = hook_x

        dist_x = hook_x - target_x
        steps = max(1, int(math.ceil(dist_x / 0.035)))
        curr_x = hook_x
        curr_z = down_z
        for i in range(1, steps + 1):
            nx = hook_x + (target_x - hook_x) * (i / float(steps))
            if robot.move([nx, hook_y, curr_z], 0.0):
                curr_x = nx
            else:
                moved = False
                for dz in (curr_z + 0.006, min(grasp_z + 0.022, curr_z + 0.012)):
                    if robot.move([nx, hook_y, dz], 0.0):
                        curr_x = nx
                        curr_z = dz
                        moved = True
                        break
                if not moved:
                    half_nx = 0.5 * (curr_x + nx)
                    if robot.move([half_nx, hook_y, curr_z], 0.0):
                        curr_x = half_nx
                    break

        lifted_z = lift_z
        if not robot.move([curr_x, hook_y, lift_z], 0.0):
            for lz in (lift_z + 0.02, curr_z + 0.07, curr_z + 0.05):
                if robot.move([curr_x, hook_y, lz], 0.0):
                    lifted_z = lz
                    break

        curr_tool_x = curr_x
        curr_tool_y = hook_y
        for ox, oy in (
            (curr_x, hook_y - 0.10),
            (curr_x, hook_y + 0.10),
            (curr_x - 0.08, hook_y),
        ):
            if robot.move([ox, oy, lifted_z], 0.0):
                curr_tool_x = ox
                curr_tool_y = oy
                break

        obs = observe_cube(curr_tool_x, curr_tool_y, lifted_z)
        if obs is None:
            break
        new_cube_xyz, new_cube_yaw = obs
        ncx, ncy = float(new_cube_xyz[0]), float(new_cube_xyz[1])
        dist_from_base = math.hypot(ncx - base_x, ncy - base_y)
        if dist_from_base < 0.54 or attempt == 3:
            break

        moved_x = last_cx - ncx
        if moved_x < 0.04 and hook_dy > 0.058:
            dy_order = [0.056, 0.0625, 0.052, 0.067, 0.071]
        else:
            dy_order = [0.0625, 0.058, 0.067, 0.054, 0.071]

        last_cx = ncx
        last_cy = ncy

        if ncx <= -0.25 and abs(ncy) >= 0.42:
            lat = try_lateral_push(ncx, ncy, new_cube_yaw, curr_tool_x, curr_tool_y)
            if lat is not None:
                curr_tool_x, curr_tool_y, lifted_z = lat
                obs2 = observe_cube(curr_tool_x, curr_tool_y, lifted_z)
                if obs2 is not None:
                    new_cube_xyz, new_cube_yaw = obs2
                    ncx, ncy = float(new_cube_xyz[0]), float(new_cube_xyz[1])
                    last_cx, last_cy = ncx, ncy
                    if math.hypot(ncx - base_x, ncy - base_y) < 0.54:
                        break

        re = try_rehook(ncx, ncy, new_cube_yaw, curr_tool_x, curr_tool_y, dy_order)
        if re is not None:
            hook_x, hook_y, hook_dy, lift_z, down_z = re
            curr_tool_x, curr_tool_y = hook_x, hook_y
        else:
            lat = try_lateral_push(ncx, ncy, new_cube_yaw, curr_tool_x, curr_tool_y)
            if lat is None:
                break
            curr_tool_x, curr_tool_y, lifted_z = lat
            obs3 = observe_cube(curr_tool_x, curr_tool_y, lifted_z)
            if obs3 is None:
                break
            ncx, ncy = float(obs3[0][0]), float(obs3[0][1])
            new_cube_yaw = float(obs3[1])
            last_cx, last_cy = ncx, ncy
            if math.hypot(ncx - base_x, ncy - base_y) < 0.54:
                break
            re = try_rehook(ncx, ncy, new_cube_yaw, curr_tool_x, curr_tool_y, dy_order)
            if re is None:
                break
            hook_x, hook_y, hook_dy, lift_z, down_z = re
            curr_tool_x, curr_tool_y = hook_x, hook_y