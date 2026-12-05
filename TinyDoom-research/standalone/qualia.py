"""Optional CLI replay adapter: preserve local outputs, skip hosted recording."""


class _NoHostedRecording:
    def __init__(self, name):
        self.name = name

    async def write(self, records, **_):
        return {'recording': 'hosted evidence skipped in standalone mode', 'name': self.name, 'rows': len(records)}

    async def flush(self):
        return {'recording': 'hosted evidence skipped in standalone mode', 'name': self.name}


def table(name, **_):
    return _NoHostedRecording(name)
