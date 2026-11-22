// connects to any Bluetooth LE heart-rate monitor (Garmin, Polar,
// Apple Watch, chest straps) via the standard Heart Rate Service
// (UUID 0x180D / Characteristic 0x2A37) and pushes readings to a callback.

const HR_SERVICE = 0x180D;
const HR_CHARACTERISTIC = 0x2A37;

export class BleHeartRate {
    /**
     * @param {(bpm: number) => void} onReading called on each new HR value
     * @param {(state: string) => void} onStatus called with status strings
     */
    constructor(onReading, onStatus) {
        this._onReading = onReading;
        this._onStatus = onStatus ?? (() => { });
        this._device = null;
        this._char = null;
        this._handler = null;
    }

    /** True if currently connected */
    get connected() {
        return this._device?.gatt?.connected ?? false;
    }

    /** Device name once connected, else null */
    get deviceName() {
        return this._device?.name ?? null;
    }

    /** Open the device picker, connect, and start HR notifications. */
    async connect() {
        if (!navigator.bluetooth) {
            throw new Error(
                'Web Bluetooth is not available. Use Chrome or Edge on desktop/Android ' +
                '(not Safari, Firefox, or iOS).'
            );
        }

        this._onStatus('bt: scanning…');

        this._device = await navigator.bluetooth.requestDevice({
            filters: [{ services: [HR_SERVICE] }],
        });

        this._onStatus(`bt: connecting to ${this._device.name ?? 'device'}…`);

        this._device.addEventListener('gattserverdisconnected', () => {
            this._onStatus('bt: disconnected');
            this._char = null;
            this._handler = null;
        });

        const server = await this._device.gatt.connect();
        const service = await server.getPrimaryService(HR_SERVICE);
        this._char = await service.getCharacteristic(HR_CHARACTERISTIC);

        this._handler = (event) => {
            const bpm = parseHeartRate(event.target.value);
            if (bpm !== null) this._onReading(bpm);
        };

        this._char.addEventListener('characteristicvaluechanged', this._handler);
        await this._char.startNotifications();

        this._onStatus(`bt: connected — ${this._device.name ?? 'HR monitor'}`);
    }

    async disconnect() {
        if (this._char && this._handler) {
            try {
                await this._char.stopNotifications();
            } catch (_) { /* ignore if already disconnected */ }
            this._char.removeEventListener('characteristicvaluechanged', this._handler);
        }
        if (this._device?.gatt?.connected) {
            this._device.gatt.disconnect();
        }
        this._char = null;
        this._handler = null;
        this._onStatus('bt: disconnected');
    }
}

function parseHeartRate(dataView) {
    if (!dataView || dataView.byteLength < 2) return null;
    const flags = dataView.getUint8(0);
    const is16 = (flags & 0x01) !== 0;
    const bpm = is16 ? dataView.getUint16(1, /*littleEndian=*/true)
        : dataView.getUint8(1);
    return bpm > 0 && bpm < 300 ? bpm : null;
}
